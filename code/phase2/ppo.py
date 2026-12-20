"""PPO agent (paper Table 2: lr 3e-4, clip 0.2, GAE 0.95, gamma 0.99,
batch 64, K=10 epochs, Adam). c1=0.5, c2=0.01, max-grad-norm 0.5 and
KL early stopping at 0.02 are our choices (paper silent): the KL stop
is the standard PPO safeguard against a single update destroying the
policy (observed in the first pilot: vanilla-PPO seed 12 collapsed at
episode 206, acceptance 0.80 -> 0.10, entropy 2.3 -> 0.2, and never
recovered). One update per episode: the rollout is the episode's steps,
advantages by GAE, then K epochs over shuffled minibatches of 64.
"""
import numpy as np
import torch
import torch.nn.functional as F
from torch.distributions import Categorical


def obs_to_tensors(obs, n_nodes, device, kind):
    nf = torch.as_tensor(obs['node_feats'], dtype=torch.float32,
                         device=device).unsqueeze(0)
    gl = torch.as_tensor(obs['global'], dtype=torch.float32,
                         device=device).unsqueeze(0)
    mask = torch.as_tensor(obs['mask'], dtype=torch.bool,
                           device=device).unsqueeze(0)
    if kind == 'gnn':
        ei = torch.as_tensor(obs['edge_index'], dtype=torch.long,
                             device=device)
        ea = torch.as_tensor(obs['edge_attr'], dtype=torch.float32,
                             device=device).unsqueeze(0)
        return {'node_feats': nf, 'edge_index': ei, 'edge_attr': ea,
                'global': gl, 'mask': mask}
    return {'node_feats': nf, 'global': gl, 'mask': mask}


def model_forward(model, tensors, kind):
    if kind == 'gnn':
        return model(tensors['node_feats'], tensors['edge_index'],
                     tensors['edge_attr'], tensors['global'],
                     tensors['mask'])
    return model(tensors['node_feats'], tensors['global'],
                 tensors['mask'])


class PPOAgent:
    def __init__(self, model, cfg, n_nodes, kind, device='cpu'):
        self.model = model.to(device)
        self.kind = kind
        self.n_nodes = n_nodes
        self.device = device
        p = cfg['ppo']
        self.lr = p['lr']
        self.clip = p['clip_eps']
        self.gamma = p['gamma']
        self.lam = p['gae_lambda']
        self.batch = p['batch_size']
        self.epochs = p['epochs_k']
        self.c1 = p['value_coef_c1']
        self.c2 = p['entropy_coef_c2']
        self.max_grad_norm = p['max_grad_norm']
        self.kl_target = p.get('kl_target', 0.02)
        self.opt = torch.optim.Adam(self.model.parameters(), lr=self.lr,
                                    eps=p['adam_eps'])
        self.clear()

    def clear(self):
        self.buf = {k: [] for k in
                    ('node_feats', 'edge_index', 'edge_attr', 'global',
                     'mask', 'action', 'logprob', 'reward', 'value',
                     'done')}

    def act(self, obs, deterministic=False):
        tensors = obs_to_tensors(obs, self.n_nodes, self.device, self.kind)
        with torch.no_grad():
            logits, value = model_forward(self.model, tensors, self.kind)
            dist = Categorical(logits=logits)
            if deterministic:
                action = int(torch.argmax(logits, dim=-1).item())
            else:
                action = int(dist.sample().item())
            logprob = float(dist.log_prob(
                torch.tensor(action, device=self.device)).item())
        return action, logprob, float(value.item())

    def value(self, obs):
        tensors = obs_to_tensors(obs, self.n_nodes, self.device, self.kind)
        with torch.no_grad():
            _, v = model_forward(self.model, tensors, self.kind)
        return float(v.item())

    def store(self, obs, action, logprob, reward, value, done):
        self.buf['node_feats'].append(obs['node_feats'])
        self.buf['edge_index'].append(obs['edge_index'])
        self.buf['edge_attr'].append(obs['edge_attr'])
        self.buf['global'].append(obs['global'])
        self.buf['mask'].append(obs['mask'])
        self.buf['action'].append(action)
        self.buf['logprob'].append(logprob)
        self.buf['reward'].append(reward)
        self.buf['value'].append(value)
        self.buf['done'].append(done)

    def _compute_returns(self):
        """GAE over the stored trajectory. Episode ends with done=True,
        so no bootstrapping beyond the last value (0)."""
        rewards = self.buf['reward']
        values = self.buf['value']
        dones = self.buf['done']
        T = len(rewards)
        adv = np.zeros(T, dtype=np.float64)
        last_gae = 0.0
        for t in reversed(range(T)):
            next_val = 0.0 if dones[t] else values[t + 1]
            next_nonterm = 0.0 if dones[t] else 1.0
            delta = (rewards[t] + self.gamma * next_val * next_nonterm
                     - values[t])
            last_gae = (delta + self.gamma * self.lam * next_nonterm
                        * last_gae)
            adv[t] = last_gae
        ret = adv + np.asarray(values, dtype=np.float64)
        return adv, ret

    def update(self):
        T = len(self.buf['reward'])
        if T == 0:
            return {}
        adv, ret = self._compute_returns()
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        nf = torch.as_tensor(np.stack(self.buf['node_feats']),
                             dtype=torch.float32, device=self.device)
        gl = torch.as_tensor(np.stack(self.buf['global']),
                             dtype=torch.float32, device=self.device)
        mask = torch.as_tensor(np.stack(self.buf['mask']), dtype=torch.bool,
                               device=self.device)
        act = torch.as_tensor(self.buf['action'], dtype=torch.long,
                              device=self.device)
        old_lp = torch.as_tensor(self.buf['logprob'], dtype=torch.float32,
                                 device=self.device)
        ret_t = torch.as_tensor(ret, dtype=torch.float32, device=self.device)
        adv_t = torch.as_tensor(adv, dtype=torch.float32, device=self.device)
        if self.kind == 'gnn':
            # edge_index is static per topology (shared across the
            # batch); edge_attr varies per step -> stacked [T,E,2].
            ei = torch.as_tensor(self.buf['edge_index'][0],
                                 dtype=torch.long, device=self.device)
            ea = torch.as_tensor(np.stack(self.buf['edge_attr']),
                                 dtype=torch.float32, device=self.device)
            tensors = {'node_feats': nf, 'edge_index': ei,
                       'edge_attr': ea, 'global': gl, 'mask': mask}
        else:
            tensors = {'node_feats': nf, 'global': gl, 'mask': mask}
        stats = {}
        kl_stop = False
        for _ in range(self.epochs):
            idx = torch.randperm(T, device=self.device)
            for s in range(0, T, self.batch):
                mb = idx[s:s + self.batch]
                bt = {}
                for k, v in tensors.items():
                    if k == 'edge_index':
                        bt[k] = v  # shared across the batch, not indexed
                    elif torch.is_tensor(v):
                        bt[k] = v[mb]
                    else:
                        bt[k] = v
                logits, value = model_forward(self.model, bt, self.kind)
                dist = Categorical(logits=logits)
                logp = dist.log_prob(act[mb])
                # KL safeguard: stop the update if the policy has
                # already moved too far from the behaviour policy.
                approx_kl = float((old_lp[mb] - logp).mean().item())
                if approx_kl > self.kl_target:
                    kl_stop = True
                    break
                ratio = torch.exp(logp - old_lp[mb])
                surr1 = ratio * adv_t[mb]
                surr2 = torch.clamp(ratio, 1 - self.clip,
                                    1 + self.clip) * adv_t[mb]
                loss_pi = -torch.min(surr1, surr2).mean()
                loss_v = F.mse_loss(value, ret_t[mb])
                loss_ent = -dist.entropy().mean()
                loss = loss_pi + self.c1 * loss_v + self.c2 * loss_ent
                self.opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(),
                                               self.max_grad_norm)
                self.opt.step()
                stats = {'loss_pi': float(loss_pi.item()),
                         'loss_v': float(loss_v.item()),
                         'entropy': float(-loss_ent.item()),
                         'kl': approx_kl}
            if kl_stop:
                break
        stats['kl_stop'] = kl_stop
        self.clear()
        return stats
