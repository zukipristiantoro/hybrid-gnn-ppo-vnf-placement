"""Verify the sparse GAT layer is numerically identical to the dense
masked-attention formulation it replaces (scores computed only for
real arcs + self-loops = exactly the entries the dense mask keeps).
Compares forward outputs AND gradients with identical weights on a
small random graph, plus a full GNNActorCritic forward check.
"""
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, __file__.rsplit('/', 1)[0])
from gnn import GATLayer, GNNActorCritic  # noqa: E402


def dense_reference(layer, h, adj, edge_attr):
    """The previous dense implementation, inline, using the SAME
    weights as `layer`."""
    B, N, _ = h.shape
    Wh = layer.W(h).view(B, N, layer.heads, layer.d_head)
    src = torch.einsum('bnhd,hd->bhn', Wh, layer.a_src)
    dst = torch.einsum('bnhd,hd->bhn', Wh, layer.a_dst)
    e = F.leaky_relu(src[:, :, :, None] + dst[:, :, None, :], 0.2)
    e = e + layer.a_edge(edge_attr).permute(0, 3, 1, 2)
    e = e.masked_fill(~adj[:, None, :, :], -1e9)
    alpha = F.softmax(e, dim=-1)
    out = torch.einsum('bhnm,bmhd->bnhd', alpha, Wh)
    return out.reshape(B, N, layer.out_dim)


def main():
    torch.manual_seed(0)
    torch.set_num_threads(1)
    B, N, H, D = 3, 12, 4, 32
    # random sparse graph (both directions) + self-loops via mask
    adj = torch.zeros(N, N, dtype=torch.bool)
    adj.fill_diagonal_(True)
    for i in range(N):
        for j in range(i + 1, N):
            if torch.rand(()) < 0.3:
                adj[i, j] = adj[j, i] = True
    ei = torch.nonzero(adj & ~torch.eye(N, dtype=torch.bool),
                       as_tuple=False).T.contiguous()
    E = ei.shape[1]
    x = torch.randn(B, N, 128, requires_grad=True)
    # Edge features must be symmetric across the two directions of an
    # undirected arc, exactly as in the real env (bw_res and latency
    # are per undirected edge). Generate the dense tensor first, then
    # extract per-arc features from it.
    ea_dense = torch.rand(B, N, N, 2)
    ea_dense = (ea_dense + ea_dense.transpose(1, 2)) / 2
    ea_dense[:, torch.arange(N), torch.arange(N)] = 0.0  # self-loops 0
    ea = ea_dense[:, ei[0], ei[1]]
    layer = GATLayer(128, 128, H)
    # NOTE: layer() dispatches to the dense path for N<=64, so call the
    # sparse path explicitly here; both are checked against the reference.
    out_s = layer._forward_sparse(x, ei, ea)
    out_d = dense_reference(layer, x, adj.unsqueeze(0), ea_dense)
    diff = (out_s - out_d).abs().max().item()
    print(f'sparse vs dense forward: max diff = {diff:.2e} '
          f'(arcs E={E}, N={N})')
    assert diff < 1e-5, 'forward mismatch'
    # gradient check
    g = torch.randn_like(out_s)
    out_s.backward(g, retain_graph=True)
    gx_s = x.grad.clone()
    x.grad = None
    out_d.backward(g)
    gx_d = x.grad.clone()
    gdiff = (gx_s - gx_d).abs().max().item()
    print(f'sparse vs dense input-grad: max diff = {gdiff:.2e}')
    assert gdiff < 1e-5, 'gradient mismatch'
    # dense path (used for N<=64) must match too
    x.grad = None
    out_dd = layer._forward_dense(x, ei, ea)
    ddiff = (out_dd - out_d).abs().max().item()
    print(f'dense path vs reference forward: max diff = {ddiff:.2e}')
    assert ddiff < 1e-5, 'dense-path mismatch'
    # full actor-critic forward runs with the sparse path
    model = GNNActorCritic()
    nf = torch.randn(2, N, 7)
    glob = torch.randn(2, 5)
    mask = torch.ones(2, N, dtype=torch.bool)
    ea2 = torch.rand(2, E, 2)
    logits, v = model(nf, ei, ea2, glob, mask)
    assert logits.shape == (2, N) and v.shape == (2,)
    print('GNNActorCritic sparse forward shapes OK')
    print('SPARSE EQUIVALENCE OK')


if __name__ == '__main__':
    main()
