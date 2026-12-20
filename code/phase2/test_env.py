"""Smoke tests for Phase 2: env mechanics, routing equivalence, model
shapes, PPO update, and throughput measurement. Run before training.
"""
import os
import sys
import time

import numpy as np
import torch
import yaml

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE, '..', 'phase1'))
sys.path.insert(0, BASE)

from code.simulator import Substrate  # noqa: E402
from env import VNFEnv  # noqa: E402
from gnn import GNNActorCritic, MLPActorCritic  # noqa: E402
from ppo import PPOAgent, obs_to_tensors, model_forward  # noqa: E402

P1BASE = os.path.join(BASE, '..', 'phase1')
DATA = os.path.join(P1BASE, 'data')


def load_cfgs():
    with open(os.path.join(P1BASE, 'code', 'config.yaml')) as f:
        cfg1 = yaml.safe_load(f)
    with open(os.path.join(BASE, 'code', 'config.yaml')) as f:
        cfg2 = yaml.safe_load(f)
    return cfg1, cfg2


def test_env():
    cfg1, cfg2 = load_cfgs()
    env = VNFEnv('Geant2012', cfg1, cfg2, DATA, n_requests=20,
                 horizon=200, stream_seed=11)
    obs = env.reset()
    assert obs['node_feats'].shape == (40, 7), obs['node_feats'].shape
    assert obs['edge_attr'].shape[1] == 2
    assert obs['mask'].dtype == bool
    # mask correctness: masked-out nodes must be infeasible
    req = env.cur_req
    for i in range(env.n_nodes):
        feas = env.sub.node_free(env.nodes[i], req.vnf_cpu[0],
                                 req.vnf_mem[0])
        assert bool(obs['mask'][i]) == feas, f'mask mismatch node {i}'
    steps = 0
    t0 = time.time()
    # random masked policy
    obs = env.reset()
    done = False
    while not done:
        mask = obs['mask']
        feas = np.where(mask)[0]
        a = int(np.random.choice(feas))
        obs, r, done, _ = env.step(a)
        steps += 1
        assert np.isfinite(r), 'non-finite reward'
        if obs is not None:
            assert obs['mask'].any(), 'dead state: no feasible node'
    m = env.episode_metrics()
    print(f"ENV OK: {steps} steps, {m['n_requests']} req, "
          f"acc={m['acceptance_ratio']:.3f}, return={m['ep_return']:.1f}, "
          f"frag={m['fragmentation']:.4f}, lat={m['mean_latency_ms']:.1f}ms, "
          f"sla={m['sla_violation_rate']:.3f}")
    dt = time.time() - t0
    print(f"  env throughput: {steps / dt:.0f} steps/s (random policy)")


def test_routing():
    """_route_leg must return the exact bandwidth-constrained
    latency-shortest path whenever one exists (k-shortest cache or the
    Dijkstra fallback), and None exactly when none exists. The exact
    answer is computed BEFORE each call because _route_leg allocates
    bandwidth on success."""
    cfg1, cfg2 = load_cfgs()
    env = VNFEnv('Geant2012', cfg1, cfg2, DATA, n_requests=5,
                 horizon=200, stream_seed=11)
    rng = np.random.default_rng(0)
    for _ in range(200):
        i, j = rng.integers(0, env.n_nodes, 2)
        p_exact, lat_exact = env.sub.shortest_path(
            env.nodes[int(i)], env.nodes[int(j)], 50.0)
        p, lat = env._route_leg(int(i), int(j), 50.0)
        if p_exact is None:
            assert p is None, f'leg {i}->{j}: exact=None but routed'
        else:
            assert p is not None, f'leg {i}->{j}: exact found but routed None'
            assert abs(lat - lat_exact) < 1e-6, f'{lat} vs {lat_exact}'
    print('ROUTING OK: 200 random legs match exact BW-constrained Dijkstra')


def test_models():
    cfg1, cfg2 = load_cfgs()
    env = VNFEnv('Geant2012', cfg1, cfg2, DATA, n_requests=5,
                 horizon=200, stream_seed=11)
    obs = env.reset()
    torch.manual_seed(0)
    gnn = GNNActorCritic()
    t = obs_to_tensors(obs, 40, 'cpu', 'gnn')
    logits, value = model_forward(gnn, t, 'gnn')
    assert logits.shape == (1, 40) and value.shape == (1,)
    assert torch.isfinite(logits[0][obs['mask']]).all()
    assert (logits[0][~obs['mask']] < -1e8).all(), 'mask not applied'
    mlp = MLPActorCritic(40)
    t2 = obs_to_tensors(obs, 40, 'cpu', 'mlp')
    logits2, value2 = model_forward(mlp, t2, 'mlp')
    assert logits2.shape == (1, 40) and value2.shape == (1,)
    print('MODELS OK: GNN + MLP forward shapes and masking correct')


def test_ppo_update():
    cfg1, cfg2 = load_cfgs()
    torch.manual_seed(0)
    np.random.seed(0)
    env = VNFEnv('Geant2012', cfg1, cfg2, DATA, n_requests=30,
                 horizon=200, stream_seed=11)
    agent = PPOAgent(GNNActorCritic(), cfg2, 40, 'gnn')
    obs = env.reset()
    done = False
    t0 = time.time()
    while not done:
        a, lp, v = agent.act(obs)
        obs2, r, done, _ = env.step(a)
        agent.store(obs, a, lp, r, v, done)
        obs = obs2
    stats = agent.update()
    dt = time.time() - t0
    assert all(np.isfinite(v) for v in stats.values()), stats
    m = env.episode_metrics()
    print(f"PPO OK: 30-req episode, {m['ep_steps']} steps, "
          f"return={m['ep_return']:.1f}, acc={m['acceptance_ratio']:.2f}, "
          f"loss_pi={stats['loss_pi']:.3f}, loss_v={stats['loss_v']:.3f}, "
          f"entropy={stats['entropy']:.3f}")
    print(f"  episode wall time: {dt:.1f}s (incl. one PPO update)")
    print(f"  -> 500 episodes x 100 req would take ~{dt * 500 / 60:.0f} min "
          f"for this config (before parallelisation)")


if __name__ == '__main__':
    torch.set_num_threads(1)
    test_env()
    test_routing()
    test_models()
    test_ppo_update()
    print('ALL TESTS PASSED')
