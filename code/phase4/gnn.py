"""Neural models for Phase 2.

GNN-PPO (paper Table 2: 3 GNN layers, 4 attention heads, hidden 128):
  - Manual multi-head graph attention (GAT-style), plain PyTorch (no
    torch-geometric dependency). Edge features (residual bandwidth
    fraction, latency fraction) enter the attention logits. Self-loops
    included. ELU between layers.
  - SPARSE attention: scores are computed only for real arcs +
    self-loops, which is mathematically identical to dense masked
    attention over the same graph (the dense mask keeps exactly those
    entries) but ~10-60x cheaper on sparse topologies. This matters:
    dense attention on Cogentco (N=197) cost 54.8 s/episode; sparse
    brings it to a few seconds. Equivalence with the dense formulation
    is verified in code/test_sparse.py (max diff < 1e-5).
  - Actor: per-node MLP on [node_embedding; global_feats] -> logit.
    Infeasible nodes are masked with -1e9 before softmax.
  - Critic: MLP on [mean node embedding; global_feats] -> value.
  Tensor shapes (B = batch, N = nodes, E = directed arcs):
    node_feats [B,N,7], edge_index [2,E] (shared, both directions),
    edge_attr [B,E,2], mask [B,N] (bool), global [B,5]
    -> logits [B,N], value [B].

Vanilla PPO ablation (same PPO, same hyperparameters):
  - MLP encoder over the flattened state: node feats [B,N*7] + global
    [B,5] -> hidden 256 x2 -> actor head [B,N] logits, critic head [B].
  - Note the input size depends on N, so one MLP model is trained per
    topology, exactly like the GNN models.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class GATLayer(nn.Module):
    def __init__(self, in_dim, out_dim, heads, edge_dim=2, dropout=0.0, use_attention=True):
        self.use_attention = use_attention
        super().__init__()
        self.heads = heads
        self.out_dim = out_dim
        assert out_dim % heads == 0
        self.d_head = out_dim // heads
        self.W = nn.Linear(in_dim, out_dim, bias=False)
        self.a_src = nn.Parameter(torch.empty(heads, self.d_head))
        self.a_dst = nn.Parameter(torch.empty(heads, self.d_head))
        self.a_edge = nn.Linear(edge_dim, heads, bias=False)
        nn.init.xavier_uniform_(self.a_src)
        nn.init.xavier_uniform_(self.a_dst)
        self.dropout = nn.Dropout(dropout)
        self.leaky = nn.LeakyReLU(0.2)

    def forward(self, h, edge_index, edge_attr):
        """Sparse GAT layer.
        h [B,N,F_in], edge_index [2,E] long (both directions, no
        self-loops), edge_attr [B,E,2]. Returns [B,N,out_dim] (heads
        concatenated, so width stays out_dim in every layer).
        Dispatch: dense bmm path for small graphs (N<=64, where the
        dense [B,H,N,N] tensors are cheap), sparse path for large
        graphs (Cogentco N=197, where dense costs 54.8 s/episode).
        Both paths compute the same attention; see test_sparse.py."""
        B, N, _ = h.shape
        if N <= 64:
            return self._forward_dense(h, edge_index, edge_attr)
        return self._forward_sparse(h, edge_index, edge_attr)

    def _scores(self, Wh, src_all, dst_all, ea_all):
        """Attention logits (before masking/softmax). NOTE the index
        convention, which mirrors the dense formulation exactly:
        dense e[b,h,i,j] = LeakyReLU(a_src.Wh[i] + a_dst.Wh[j]) + edge,
        with i = DESTINATION node and j = SOURCE node (alpha[n,m]
        weights source m for destination n). So for an arc src->dst:
        a_src multiplies the DESTINATION embedding, a_dst the SOURCE
        embedding. The edge term is added AFTER LeakyReLU, as in the
        dense formulation the pilot models were trained with.
        Optimisation: project per node once ([B,H,N]), then gather to
        edges, instead of gathering [B,E,H,d] and contracting."""
        s_src = torch.einsum('bnhd,hd->bhn', Wh, self.a_src)  # [B,H,N]
        s_dst = torch.einsum('bnhd,hd->bhn', Wh, self.a_dst)
        s = self.leaky(s_src[:, :, dst_all].permute(0, 2, 1)
                       + s_dst[:, :, src_all].permute(0, 2, 1))
        s = s + self.a_edge(ea_all)  # [B,E+N,H]
        return s

    def _forward_sparse(self, h, edge_index, edge_attr):
        B, N, _ = h.shape
        device = h.device
        src, dst = edge_index[0], edge_index[1]
        # append self-loops (edge features zero, matching the dense
        # formulation where non-arc entries of the edge tensor are 0)
        loop = torch.arange(N, device=device)
        src_all = torch.cat([src, loop])
        dst_all = torch.cat([dst, loop])
        ea_all = torch.cat([
            edge_attr,
            torch.zeros(B, N, edge_attr.shape[-1], dtype=edge_attr.dtype,
                        device=device)], dim=1)  # [B,E+N,2]
        Wh = self.W(h).view(B, N, self.heads, self.d_head)
        s = self._scores(Wh, src_all, dst_all, ea_all)
        # segment softmax over incoming edges per destination node
        idx = dst_all.view(1, -1, 1).expand(B, -1, self.heads)
        m = torch.full((B, N, self.heads), -1e30, device=device,
                       dtype=s.dtype)
        m.scatter_reduce_(1, idx, s, reduce='amax', include_self=True)
        if not self.use_attention:
            e = torch.ones_like(s)
        else:
            e = torch.exp(s - m[:, dst_all])  # [B,E+N,H]
        denom = torch.zeros(B, N, self.heads, device=device, dtype=s.dtype)
        denom.index_add_(1, dst_all, e)
        alpha = e / denom[:, dst_all].clamp(min=1e-12)
        alpha = self.dropout(alpha)
        out = torch.zeros(B, N, self.heads, self.d_head, device=device,
                          dtype=h.dtype)
        out.index_add_(1, dst_all, alpha.unsqueeze(-1) * Wh[:, src_all])
        return out.reshape(B, N, self.out_dim)

    def _forward_dense(self, h, edge_index, edge_attr):
        B, N, _ = h.shape
        device = h.device
        adj = torch.zeros(N, N, dtype=torch.bool, device=device)
        adj[edge_index[0], edge_index[1]] = True
        adj.fill_diagonal_(True)
        ea_dense = torch.zeros(B, N, N, edge_attr.shape[-1],
                               dtype=edge_attr.dtype, device=device)
        ea_dense[:, edge_index[0], edge_index[1]] = edge_attr
        Wh = self.W(h).view(B, N, self.heads, self.d_head)
        src = torch.einsum('bnhd,hd->bhn', Wh, self.a_src)  # [B,H,N]
        dst = torch.einsum('bnhd,hd->bhn', Wh, self.a_dst)
        e = self.leaky(src[:, :, :, None] + dst[:, :, None, :])
        e = e + self.a_edge(ea_dense).permute(0, 3, 1, 2)
        e = e.masked_fill(~adj.unsqueeze(0).unsqueeze(0), -1e9)
        if self.use_attention:
            alpha = F.softmax(e, dim=-1)
        else:
            alpha = adj.float().unsqueeze(0).unsqueeze(0).expand(B, self.heads, N, N)
            alpha = alpha / alpha.sum(dim=-1, keepdim=True).clamp(min=1.0)
        alpha = self.dropout(alpha)
        # aggregate via bmm (3x faster than the equivalent einsum on CPU)
        Wh4 = Wh.permute(0, 2, 1, 3)  # [B,H,N,d]
        out = torch.bmm(alpha.reshape(B * self.heads, N, N),
                        Wh4.reshape(B * self.heads, N, self.d_head))
        out = out.view(B, self.heads, N, self.d_head).permute(0, 2, 1, 3)
        return out.reshape(B, N, self.out_dim)


class GNNEncoder(nn.Module):
    def __init__(self, node_dim=7, edge_dim=2, hidden=128, heads=4,
                 layers=3, dropout=0.0, use_attention=True):
        super().__init__()
        self.layers = nn.ModuleList()
        self.layers.append(GATLayer(node_dim, hidden, heads, edge_dim,
                                    dropout=dropout, use_attention=use_attention))
        for _ in range(layers - 1):
            self.layers.append(GATLayer(hidden, hidden, heads, edge_dim,
                                        dropout=dropout, use_attention=use_attention))
        self.out_dim = hidden

    def forward(self, h, edge_index, edge_attr):
        for i, layer in enumerate(self.layers):
            h = layer(h, edge_index, edge_attr)
            if i < len(self.layers) - 1:
                h = F.elu(h)
        return h  # [B,N,hidden]


class GNNActorCritic(nn.Module):
    def __init__(self, node_dim=7, edge_dim=2, global_dim=5, hidden=128,
                 heads=4, layers=3, dropout=0.0, use_attention=True):
        super().__init__()
        self.encoder = GNNEncoder(node_dim, edge_dim, hidden, heads,
                                  layers, dropout, use_attention)
        self.actor = nn.Sequential(
            nn.Linear(hidden + global_dim, hidden), nn.ELU(),
            nn.Linear(hidden, 1))
        self.critic = nn.Sequential(
            nn.Linear(hidden + global_dim, hidden), nn.ELU(),
            nn.Linear(hidden, 1))

    def forward(self, node_feats, edge_index, edge_attr, glob, mask):
        """Returns (logits [B,N] with -1e9 on masked nodes, value [B])."""
        h = self.encoder(node_feats, edge_index, edge_attr)  # [B,N,128]
        B, N, _ = h.shape
        g = glob.unsqueeze(1).expand(B, N, glob.shape[-1])
        logits = self.actor(torch.cat([h, g], dim=-1)).squeeze(-1)
        logits = logits.masked_fill(~mask, -1e9)
        pooled = h.mean(dim=1)                          # [B,128]
        value = self.critic(torch.cat([pooled, glob], dim=-1)).squeeze(-1)
        return logits, value


class MLPActorCritic(nn.Module):
    def __init__(self, n_nodes, node_dim=7, global_dim=5, hidden=256,
                 layers=2):
        super().__init__()
        self.n_nodes = n_nodes
        in_dim = n_nodes * node_dim + global_dim
        trunk = []
        d = in_dim
        for _ in range(layers):
            trunk += [nn.Linear(d, hidden), nn.ELU()]
            d = hidden
        self.trunk = nn.Sequential(*trunk)
        self.actor = nn.Linear(hidden, n_nodes)
        self.critic = nn.Linear(hidden, 1)

    def forward(self, node_feats, glob, mask):
        B = node_feats.shape[0]
        x = torch.cat([node_feats.reshape(B, -1), glob], dim=-1)
        h = self.trunk(x)
        logits = self.actor(h).masked_fill(~mask, -1e9)
        value = self.critic(h).squeeze(-1)
        return logits, value
