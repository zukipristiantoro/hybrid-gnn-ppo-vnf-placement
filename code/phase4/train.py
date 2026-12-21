"""Train one GNN-PPO or vanilla-PPO model on one topology.

Each episode uses a fresh request stream:
  stream_seed = 20000 + train_seed * 100000 + episode
so the agent generalises across streams (the substrate instance is
fixed, seed_base=1000, exactly as in Phase 1 evaluation).

Checkpoints: <ckpt_dir>/ckpt_ep{ep}.pt every 250 episodes + final.
Log: <ckpt_dir>/train_log.csv (one row per episode).
"""
import argparse
import csv
import json
import os
import sys
import time

import numpy as np
import torch
import yaml

LOCAL = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.join(os.path.dirname(os.path.dirname(LOCAL)), 'phase2')
sys.path.insert(0, os.path.join(BASE, '..', 'phase1'))
sys.path.insert(0, os.path.join(BASE, 'code'))
sys.path.insert(0, LOCAL)

from env import VNFEnv  # noqa: E402
from gnn import GNNActorCritic, MLPActorCritic  # noqa: E402
from ppo import PPOAgent  # noqa: E402

P1BASE = os.path.join(BASE, '..', 'phase1')
DATA = os.path.join(P1BASE, 'data')


def load_cfgs():
    with open(os.path.join(P1BASE, 'code', 'config.yaml')) as f:
        cfg1 = yaml.safe_load(f)
    with open(os.path.join(BASE, 'code', 'config.yaml')) as f:
        cfg2 = yaml.safe_load(f)
    return cfg1, cfg2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--topo', required=True)
    ap.add_argument('--method', choices=['gnn', 'mlp'], required=True)
    ap.add_argument('--episodes', type=int, required=True)
    ap.add_argument('--seed', type=int, default=11)
    ap.add_argument('--out', required=True)
    ap.add_argument('--resume', default=None)
    ap.add_argument('--no-attention', action='store_true')
    args = ap.parse_args()

    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    cfg1, cfg2 = load_cfgs()
    os.makedirs(args.out, exist_ok=True)

    env = VNFEnv(args.topo, cfg1, cfg2, DATA,
                 n_requests=cfg2['training']['episode_requests'],
                 horizon=cfg2['simulation']['horizon_train'],
                 stream_seed=20000 + args.seed * 100000)
    n_nodes = env.n_nodes
    if args.method == 'gnn':
        model = GNNActorCritic(
            hidden=cfg2['gnn']['hidden'], heads=cfg2['gnn']['heads'],
            layers=cfg2['gnn']['layers'], dropout=cfg2['gnn']['dropout'], use_attention=not args.no_attention)
    else:
        model = MLPActorCritic(
            n_nodes, hidden=cfg2['mlp_ablation']['hidden'],
            layers=cfg2['mlp_ablation']['layers'])
    agent = PPOAgent(model, cfg2, n_nodes, args.method)
    start_ep = 0
    if args.resume:
        sd = torch.load(args.resume, map_location='cpu', weights_only=True)
        model.load_state_dict(sd['model'])
        start_ep = sd['episode'] + 1
        print(f"resumed from {args.resume} at episode {start_ep}")

    log_path = os.path.join(args.out, 'train_log.csv')
    write_header = not (args.resume and os.path.exists(log_path))
    logf = open(log_path, 'a', newline='')
    w = csv.writer(logf)
    if write_header:
        w.writerow(['episode', 'return', 'acceptance', 'steps',
                    'mean_latency_ms', 'sla_violation', 'loss_pi',
                    'loss_v', 'entropy', 'kl', 'kl_stop', 'wall_s'])
    t_start = time.time()
    for ep in range(start_ep, args.episodes):
        env.stream_seed = 20000 + args.seed * 100000 + ep
        obs = env.reset()
        done = False
        while not done:
            a, lp, v = agent.act(obs)
            obs2, r, done, _ = env.step(a)
            agent.store(obs, a, lp, r, v, done)
            obs = obs2
        stats = agent.update()
        m = env.episode_metrics()
        w.writerow([ep, round(m['ep_return'], 3),
                    round(m['acceptance_ratio'], 4), m['ep_steps'],
                    round(m['mean_latency_ms'], 2),
                    round(m['sla_violation_rate'], 4),
                    round(stats.get('loss_pi', float('nan')), 4),
                    round(stats.get('loss_v', float('nan')), 4),
                    round(stats.get('entropy', float('nan')), 3),
                    round(stats.get('kl', float('nan')), 4),
                    int(stats.get('kl_stop', False)),
                    round(time.time() - t_start, 1)])
        logf.flush()
        if (ep + 1) % 50 == 0 or ep == 0:
            print(f"[{args.topo}/{args.method}/s{args.seed}] ep {ep+1}/"
                  f"{args.episodes} return={m['ep_return']:.1f} "
                  f"acc={m['acceptance_ratio']:.3f} "
                  f"lat={m['mean_latency_ms']:.1f}ms "
                  f"sla={m['sla_violation_rate']:.3f} "
                  f"elapsed={time.time()-t_start:.0f}s", flush=True)
        # Checkpoint every 50 episodes (a long background run may be
        # interrupted; resume with --resume <ckpt> --episodes <total>).
        if (ep + 1) % 50 == 0 or ep == args.episodes - 1:
            torch.save({'model': model.state_dict(), 'episode': ep,
                        'topo': args.topo, 'method': args.method,
                        'seed': args.seed},
                       os.path.join(args.out, f'ckpt_ep{ep+1}.pt'))
    logf.close()
    print(f"DONE {args.topo}/{args.method}/s{args.seed}: "
          f"{args.episodes} episodes in {time.time()-t_start:.0f}s")


if __name__ == '__main__':
    main()
