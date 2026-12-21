"""Phase 3 empirical strengthening for the GNN-PPO RESTI paper.

No retraining; existing Phase 2 checkpoints and protocol reused exactly:
30 evaluation streams (seeds 101-130), horizon 1000, per-topology
lambda/SLA from phase2 config, same six metrics, mean +- 95% CI over
30 stream-level values (RL stream value = mean over model seeds),
Wilcoxon signed-rank alpha=0.05. Checkpoints loaded weights_only=True.

Tasks:
1. BFD + Random Fit baselines, 4 topologies x 30 streams.
2. Per-request logging re-evaluation of GNN-PPO, vanilla PPO (MLP),
   FFD (all model seeds, all 30 streams, all 4 topologies).
3. Load sensitivity: arrival-rate scale 0.5/1.5/2.0 for GNN-PPO,
   vanilla PPO and FFD (scale 1.0 taken from Phase 2 eval_all.csv,
   not re-run), 30 streams, 4 topologies.

Outputs go to experiments/phase3/results/. Phase 1/2 files untouched.
Random Fit RNG: numpy default_rng(20000 + stream_seed) per stream run.
"""
import copy
import csv
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PHASE3 = os.path.dirname(HERE)
EXP = os.path.dirname(PHASE3)
PHASE2 = os.path.join(EXP, 'phase2')
PHASE1 = os.path.join(EXP, 'phase1')
RESULTS = os.path.join(PHASE3, 'results')
sys.path.insert(0, PHASE1)
sys.path.insert(0, os.path.join(PHASE2, 'code'))
sys.path.insert(0, HERE)

TOPOS = ['Geant2012', 'Cogentco', 'Uunet', 'Abilene']
STREAMS = list(range(101, 131))
METRICS = ['acceptance_ratio', 'utilization', 'fragmentation',
           'mean_latency_ms', 'energy_kw_tu', 'sla_violation_rate']
CKPTS = {
    ('Geant2012', 'gnn'): {11: 'pilot/geant_gnn_s11/ckpt_ep500.pt',
                           12: 'pilot/geant_gnn_s12/ckpt_ep500.pt',
                           13: 'main/geant_gnn_s13/ckpt_ep500.pt'},
    ('Geant2012', 'mlp'): {11: 'pilot/geant_mlp_s11/ckpt_ep500.pt',
                           12: 'pilot/geant_mlp_s12/ckpt_ep500.pt',
                           13: 'main/geant_mlp_s13/ckpt_ep500.pt'},
    ('Cogentco', 'gnn'): {11: 'main/cogentco_gnn_s11/ckpt_ep500.pt'},
    ('Cogentco', 'mlp'): {11: 'main/cogentco_mlp_s11/ckpt_ep500.pt',
                          12: 'main/cogentco_mlp_s12/ckpt_ep500.pt'},
    ('Uunet', 'gnn'): {11: 'main/uunet_gnn_s11/ckpt_ep500.pt',
                       12: 'main/uunet_gnn_s12/ckpt_ep500.pt'},
    ('Uunet', 'mlp'): {11: 'main/uunet_mlp_s11/ckpt_ep500.pt',
                       12: 'main/uunet_mlp_s12/ckpt_ep500.pt'},
    ('Abilene', 'gnn'): {11: 'main/abilene_gnn_s11/ckpt_ep500.pt',
                         12: 'main/abilene_gnn_s12/ckpt_ep500.pt'},
    ('Abilene', 'mlp'): {11: 'main/abilene_mlp_s11/ckpt_ep500.pt',
                         12: 'main/abilene_mlp_s12/ckpt_ep500.pt'},
}
CKPT_ROOT = os.path.join(PHASE2, 'checkpoints')


def load_cfgs():
    import yaml
    with open(os.path.join(PHASE1, 'code', 'config.yaml')) as f:
        cfg1 = yaml.safe_load(f)
    with open(os.path.join(PHASE2, 'code', 'config.yaml')) as f:
        cfg2 = yaml.safe_load(f)
    return cfg1, cfg2


def scaled_cfg2(cfg2, topo, scale):
    cfg2 = copy.deepcopy(cfg2)
    cfg2['topologies'][topo]['lambda'] = \
        float(cfg2['topologies'][topo]['lambda']) * scale
    return cfg2


def eval_heuristic(topo, method, streams, scale=1.0, log=False):
    """FFD/BFD/Random via Phase 1 run_simulation on Substrate2,
    exactly as evaluate.eval_ffd. Returns (rows, request_logs)."""
    from code.simulator import generate_requests, run_simulation
    from code.topology import load_zoo_gml
    from code.ffd import place_ffd
    from metrics2 import Substrate2
    from heuristics import place_bfd, make_place_random
    cfg1, cfg2 = load_cfgs()
    cfg = copy.deepcopy(cfg1)
    t = cfg2['topologies'][topo]
    cfg['simulation']['arrival_rate'] = float(t['lambda']) * scale
    cfg['requests']['sla_latency_ms'] = [float(x) for x in t['sla_ms']]
    cfg['simulation']['horizon'] = cfg2['simulation']['horizon_eval']
    g = load_zoo_gml(os.path.join(PHASE1, 'data', f'{topo}.gml'))
    rows, logs = [], []
    for s in streams:
        sub = Substrate2(g, cfg, cfg['seed_base'], cfg2['fragmentation'])
        reqs = generate_requests(sub, cfg, n_target=100000, seed=s)
        if method == 'ffd':
            place = place_ffd
        elif method == 'bfd':
            place = place_bfd
        elif method == 'random':
            place = make_place_random(np.random.default_rng(20000 + s))
        else:
            raise ValueError(method)
        if log:
            base_place = place
            def place(substrate, req, _bp=base_place, _s=s):
                pl = _bp(substrate, req)
                logs.append({
                    'topology': topo, 'method': method, 'model_seed': 0,
                    'stream_seed': _s, 'request_id': req.rid,
                    'chain_len': req.chain_len,
                    'accepted': int(pl is not None),
                    'latency_ms': pl.latency if pl is not None else '',
                    'sla_ms': req.sla_ms,
                    'sla_met': int(pl.latency <= req.sla_ms)
                               if pl is not None else ''})
                return pl
        m = run_simulation(sub, reqs, place, cfg)
        rows.append({'topology': topo, 'method': method, 'model_seed': 0,
                     'stream_seed': s, 'load_scale': scale,
                     'n_requests': m['n_requests'],
                     'n_accepted': m['n_accepted'],
                     **{k: m[k] for k in METRICS}})
    return rows, logs


def eval_rl(topo, method, model_seed, streams, scale=1.0, log=False):
    """Greedy checkpoint evaluation, exactly as evaluate.eval_rl,
    with optional per-request logging via env._tally hook."""
    import torch
    from env import VNFEnv
    from gnn import GNNActorCritic, MLPActorCritic
    from ppo import PPOAgent
    torch.set_num_threads(1)
    cfg1, cfg2 = load_cfgs()
    cfg2 = scaled_cfg2(cfg2, topo, scale)
    env = VNFEnv(topo, cfg1, cfg2, os.path.join(PHASE1, 'data'),
                 n_requests=None,
                 horizon=cfg2['simulation']['horizon_eval'],
                 stream_seed=streams[0])
    if method == 'gnn':
        model = GNNActorCritic(hidden=cfg2['gnn']['hidden'],
                               heads=cfg2['gnn']['heads'],
                               layers=cfg2['gnn']['layers'],
                               dropout=cfg2['gnn']['dropout'])
    else:
        model = MLPActorCritic(env.n_nodes,
                               hidden=cfg2['mlp_ablation']['hidden'],
                               layers=cfg2['mlp_ablation']['layers'])
    ckpt = os.path.join(CKPT_ROOT, CKPTS[(topo, method)][model_seed])
    sd = torch.load(ckpt, map_location='cpu', weights_only=True)
    model.load_state_dict(sd['model'])
    model.eval()
    agent = PPOAgent(model, cfg2, env.n_nodes, method)
    rows, logs = [], []
    orig_tally = env._tally
    cur = {}
    if log:
        def tally(accepted, rej_pos):
            req = env.cur_req
            logs.append({
                'topology': topo, 'method': method,
                'model_seed': model_seed, 'stream_seed': cur['s'],
                'request_id': req.rid, 'chain_len': req.chain_len,
                'accepted': int(accepted),
                'latency_ms': env.acc_lat if accepted else '',
                'sla_ms': req.sla_ms,
                'sla_met': int(env.acc_lat <= req.sla_ms)
                           if accepted else ''})
            return orig_tally(accepted, rej_pos)
        env._tally = tally
    for s in streams:
        cur['s'] = s
        env.stream_seed = s
        obs = env.reset()
        done = False
        while not done:
            a, _, _ = agent.act(obs, deterministic=True)
            obs, _, done, _ = env.step(a)
        m = env.episode_metrics()
        rows.append({'topology': topo, 'method': method,
                     'model_seed': model_seed, 'stream_seed': s,
                     'load_scale': scale,
                     'n_requests': m['n_requests'],
                     'n_accepted': m['n_accepted'],
                     **{k: m[k] for k in METRICS}})
    return rows, logs


PARTIAL = os.path.join(RESULTS, 'partial')


def run_task(arg):
    idx, task = arg
    out_path = os.path.join(PARTIAL, f'task_{idx:03d}.json')
    if os.path.exists(out_path):
        return (idx, task, 0.0, True)
    kind = task[0]
    t0 = time.time()
    if kind == 'heur':
        _, topo, method, streams = task
        rows, _ = eval_heuristic(topo, method, streams)
        return finish(out_path, idx, task, 'heur', rows, [], t0)
    if kind == 'log_heur':
        _, topo, streams = task
        rows, logs = eval_heuristic(topo, 'ffd', streams, log=True)
        return finish(out_path, idx, task, 'log', rows, logs, t0)
    if kind == 'log_rl':
        _, topo, method, seed, streams = task
        rows, logs = eval_rl(topo, method, seed, streams, log=True)
        return finish(out_path, idx, task, 'log', rows, logs, t0)
    if kind == 'load_heur':
        _, topo, scale, streams = task
        rows, _ = eval_heuristic(topo, 'ffd', streams, scale=scale)
        return finish(out_path, idx, task, 'load', rows, [], t0)
    if kind == 'load_rl':
        _, topo, method, seed, scale, streams = task
        rows, _ = eval_rl(topo, method, seed, streams, scale=scale)
        return finish(out_path, idx, task, 'load', rows, [], t0)
    raise ValueError(task)


def finish(out_path, idx, task, kind, rows, logs, t0):
    tmp = out_path + f'.tmp{os.getpid()}'
    with open(tmp, 'w') as f:
        json.dump({'kind': kind, 'rows': rows, 'logs': logs}, f)
    os.replace(tmp, out_path)
    return (idx, task, time.time() - t0, False)


def chunks(lst, n):
    return [lst[i:i + n] for i in range(0, len(lst), n)]


def build_tasks():
    tasks = []
    # Task 1: BFD + Random, chunk Cogentco finer for load balancing
    for topo in TOPOS:
        for method in ('bfd', 'random'):
            step = 6 if topo == 'Cogentco' else 15
            for ch in chunks(STREAMS, step):
                tasks.append(('heur', topo, method, ch))
    # Task 2: per-request logging, all methods/seeds/streams
    for topo in TOPOS:
        step = 6 if topo == 'Cogentco' else 15
        for ch in chunks(STREAMS, step):
            tasks.append(('log_heur', topo, ch))
        for method in ('gnn', 'mlp'):
            for seed in CKPTS[(topo, method)]:
                for ch in chunks(STREAMS, step):
                    tasks.append(('log_rl', topo, method, seed, ch))
    # Task 3: load sensitivity, scales != 1 (1.0 from Phase 2).
    # SCOPE LIMIT (explicit, CPU budget 1.5 shared cores; Cogentco
    # GNN ~53 s/stream at 1x): Cogentco load runs use streams
    # 101-115 (15 streams) and GNN-PPO + FFD only; vanilla PPO load
    # runs only on Geant2012 + Abilene (full 30 streams). Uunet load:
    # GNN-PPO + FFD, full 30 streams.
    for topo in TOPOS:
        streams = list(range(101, 116)) if topo == 'Cogentco' else STREAMS
        methods = ('gnn', 'mlp') if topo in ('Geant2012', 'Abilene') \
            else ('gnn',)
        for scale in (0.5, 1.5, 2.0):
            step = 5 if topo == 'Cogentco' else 15
            for ch in chunks(streams, step):
                tasks.append(('load_heur', topo, scale, ch))
            for method in methods:
                for seed in CKPTS[(topo, method)]:
                    for ch in chunks(streams, step):
                        tasks.append(('load_rl', topo, method, seed,
                                      scale, ch))
    return tasks


def write_csv(path, rows, fields):
    rows = sorted(rows, key=lambda r: (r['topology'], r['method'],
                                       r.get('load_scale', 1.0),
                                       r['model_seed'], r['stream_seed'],
                                       r.get('request_id', 0)))
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    return len(rows)


def main():
    os.makedirs(PARTIAL, exist_ok=True)
    tasks = build_tasks()
    print(f'{len(tasks)} tasks', flush=True)
    t0 = time.time()
    with Pool(1) as pool:
        for i, (idx, task, dt, skipped) in enumerate(
                pool.imap_unordered(run_task, list(enumerate(tasks)))):
            print(f'[{i+1}/{len(tasks)}] task{idx} {task[0]} {task[1]} '
                  f'{dt:.0f}s{" skipped" if skipped else ""} '
                  f'elapsed={time.time()-t0:.0f}s', flush=True)
    heur_rows, log_rows, log_reqs, load_rows = [], [], [], []
    for idx in range(len(tasks)):
        with open(os.path.join(PARTIAL, f'task_{idx:03d}.json')) as f:
            d = json.load(f)
        if d['kind'] == 'heur':
            heur_rows += d['rows']
        elif d['kind'] == 'log':
            log_rows += d['rows']
            log_reqs += d['logs']
        elif d['kind'] == 'load':
            load_rows += d['rows']
    fields = ['topology', 'method', 'model_seed', 'stream_seed',
              'load_scale', 'n_requests', 'n_accepted'] + METRICS
    n1 = write_csv(os.path.join(RESULTS, 'eval_bfd_random.csv'),
                   heur_rows, fields)
    n2 = write_csv(os.path.join(RESULTS, 'eval_perrequest_runs.csv'),
                   log_rows, fields)
    n3 = write_csv(os.path.join(RESULTS, 'per_request_log.csv'),
                   log_reqs,
                   ['topology', 'method', 'model_seed', 'stream_seed',
                    'request_id', 'chain_len', 'accepted', 'latency_ms',
                    'sla_ms', 'sla_met'])
    n4 = write_csv(os.path.join(RESULTS, 'eval_load_sensitivity.csv'),
                   load_rows, fields)
    print(f'wrote heur={n1} log_runs={n2} per_request={n3} load={n4} '
          f'total_time={time.time()-t0:.0f}s')


if __name__ == '__main__':
    main()
