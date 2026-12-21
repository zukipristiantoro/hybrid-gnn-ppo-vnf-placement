"""Evaluate trained policies (greedy argmax over masked logits) and the
FFD baseline on fresh horizon-1000 streams, under the Phase 2 rules
(new fragmentation, per-topology lambda + SLA).

Design (maps to paper Sec. 2.7 "30 independent runs"):
  streams = 30 fresh request streams (seeds 101..130).
  RL: each trained model seed is evaluated on ALL 30 streams.
  FFD: evaluated directly on the 30 streams.
  Reported mean +- 95% CI is computed over the 30 stream-level values,
  where an RL stream-level value is the mean over the trained model
  seeds; Wilcoxon pairs FFD vs the RL stream-level values (n=30).
"""
import argparse
import copy
import csv
import os
import sys

import numpy as np
import torch
import yaml

LOCAL = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.join(os.path.dirname(os.path.dirname(LOCAL)), 'phase2')
sys.path.insert(0, os.path.join(BASE, '..', 'phase1'))
sys.path.insert(0, os.path.join(BASE, 'code'))
sys.path.insert(0, LOCAL)

from code.simulator import generate_requests, run_simulation  # noqa: E402
from code.topology import load_zoo_gml  # noqa: E402
from code.ffd import place_ffd  # noqa: E402
from env import VNFEnv  # noqa: E402
from gnn import GNNActorCritic, MLPActorCritic  # noqa: E402
from metrics2 import Substrate2  # noqa: E402
from ppo import PPOAgent  # noqa: E402

P1BASE = os.path.join(BASE, '..', 'phase1')
DATA = os.path.join(P1BASE, 'data')
METRICS = ['acceptance_ratio', 'utilization', 'fragmentation',
           'mean_latency_ms', 'energy_kw_tu', 'sla_violation_rate']


def load_cfgs():
    with open(os.path.join(P1BASE, 'code', 'config.yaml')) as f:
        cfg1 = yaml.safe_load(f)
    with open(os.path.join(BASE, 'code', 'config.yaml')) as f:
        cfg2 = yaml.safe_load(f)
    return cfg1, cfg2


def topo_cfg(cfg1, cfg2, topo):
    cfg = copy.deepcopy(cfg1)
    t = cfg2['topologies'][topo]
    cfg['simulation']['arrival_rate'] = float(t['lambda'])
    cfg['requests']['sla_latency_ms'] = [float(x) for x in t['sla_ms']]
    cfg['simulation']['horizon'] = cfg2['simulation']['horizon_eval']
    return cfg


def eval_rl(topo, method, ckpt_path, cfg1, cfg2, streams, no_attention=False):
    torch.set_num_threads(1)
    env = VNFEnv(topo, cfg1, cfg2, DATA, n_requests=None,
                 horizon=cfg2['simulation']['horizon_eval'],
                 stream_seed=streams[0])
    if method == 'gnn':
        model = GNNActorCritic(
            hidden=cfg2['gnn']['hidden'], heads=cfg2['gnn']['heads'],
            layers=cfg2['gnn']['layers'], dropout=cfg2['gnn']['dropout'], use_attention=not no_attention)
    else:
        model = MLPActorCritic(
            env.n_nodes, hidden=cfg2['mlp_ablation']['hidden'],
            layers=cfg2['mlp_ablation']['layers'])
    sd = torch.load(ckpt_path, map_location='cpu', weights_only=True)
    model.load_state_dict(sd['model'])
    model.eval()
    agent = PPOAgent(model, cfg2, env.n_nodes, method)
    rows = []
    for s in streams:
        env.stream_seed = s
        obs = env.reset()
        done = False
        while not done:
            a, _, _ = agent.act(obs, deterministic=True)
            obs, _, done, _ = env.step(a)
        m = env.episode_metrics()
        rows.append(m)
    return rows


def eval_ffd(topo, cfg1, cfg2, streams):
    cfg = topo_cfg(cfg1, cfg2, topo)
    g = load_zoo_gml(os.path.join(DATA, f'{topo}.gml'))
    rows = []
    for s in streams:
        sub = Substrate2(g, cfg, cfg['seed_base'],
                         cfg2['fragmentation'])
        reqs = generate_requests(sub, cfg, n_target=100000, seed=s)
        rows.append(run_simulation(sub, reqs, place_ffd, cfg))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--topo', required=True)
    ap.add_argument('--method', choices=['gnn', 'mlp', 'ffd'],
                    required=True)
    ap.add_argument('--ckpt', default=None,
                    help='checkpoint .pt (gnn/mlp, one model seed)')
    ap.add_argument('--model-seed', type=int, default=0)
    ap.add_argument('--streams', default='101-130')
    ap.add_argument('--out', required=True)
    ap.add_argument('--no-attention', action='store_true')
    ap.add_argument('--label', default=None)
    args = ap.parse_args()
    cfg1, cfg2 = load_cfgs()
    lo, hi = [int(x) for x in args.streams.split('-')]
    streams = list(range(lo, hi + 1))
    if args.method == 'ffd':
        rows = eval_ffd(args.topo, cfg1, cfg2, streams)
    else:
        assert args.ckpt, '--ckpt required for gnn/mlp'
        rows = eval_rl(args.topo, args.method, args.ckpt, cfg1, cfg2,
                       streams, no_attention=args.no_attention)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    write_header = not os.path.exists(args.out)
    with open(args.out, 'a', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['topology', 'method',
                                          'model_seed', 'stream_seed',
                                          'n_requests', 'n_accepted']
                         + METRICS)
        if write_header:
            w.writeheader()
        for s, m in zip(streams, rows):
            w.writerow({'topology': args.topo, 'method': args.label or args.method,
                        'model_seed': args.model_seed, 'stream_seed': s,
                        'n_requests': m['n_requests'],
                        'n_accepted': m['n_accepted'],
                        **{k: m[k] for k in METRICS}})
    print(f"{args.topo}/{args.method}/model{args.model_seed}: "
          f"{len(rows)} streams, "
          f"acc={np.mean([r['acceptance_ratio'] for r in rows]):.3f}, "
          f"lat={np.mean([r['mean_latency_ms'] for r in rows]):.1f}ms")


if __name__ == '__main__':
    main()
