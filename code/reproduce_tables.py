"""Reproduce manuscript Tables 3-4 and Figures 4-6 data from repo results.

Pooling rule (manuscript Section 2.7): for learned methods, average over
training seeds within each evaluation stream first, then report mean +/-
95% CI over the 30 streams (seeds 101-130). Cogentco GNN-PPO pools
training seeds 11 (results/phase2/eval_all.csv) and 12
(results/phase4/eval_cogentco_gnn_s12.csv). Geant2012 uses three seeds,
Uunet/Abilene two seeds, heuristics one deterministic run per stream.

Run from the repository root:
    python code/reproduce_tables.py
Writes results/reproduced_tables.json and prints Tables 3-4.
"""
import json
import os

import numpy as np
import pandas as pd
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
METRICS = ['acceptance_ratio', 'utilization', 'fragmentation',
           'mean_latency_ms', 'energy_kw_tu', 'sla_violation_rate']
TOPOS = ['Geant2012', 'Cogentco', 'Uunet', 'Abilene']
METHODS = ['ffd', 'bfd', 'random', 'mlp', 'gnn']
LABELS = {'ffd': 'FFD', 'bfd': 'BFD', 'random': 'Random Fit',
          'mlp': 'Vanilla PPO', 'gnn': 'GNN-PPO'}


def load():
    frames = [
        pd.read_csv(os.path.join(ROOT, 'results/phase2/eval_all.csv')),
        pd.read_csv(os.path.join(
            ROOT, 'results/phase4/eval_cogentco_gnn_s12.csv')),
        pd.read_csv(os.path.join(
            ROOT, 'results/phase3/eval_bfd_random.csv')),
    ]
    return pd.concat(frames, ignore_index=True)


def stream_level(df):
    """Average over training seeds within each stream."""
    return (df.groupby(['topology', 'method', 'stream_seed'])[METRICS]
              .mean().reset_index())


def summarise(streams):
    out = {}
    for topo in TOPOS:
        out[topo] = {}
        for method in METHODS:
            sub = streams[(streams.topology == topo)
                          & (streams.method == method)]
            assert len(sub) == 30, (topo, method, len(sub))
            out[topo][method] = {}
            for metric in METRICS:
                values = sub[metric].to_numpy()
                mean = float(values.mean())
                ci = float(stats.t.ppf(0.975, len(values) - 1)
                           * values.std(ddof=1) / np.sqrt(len(values)))
                out[topo][method][metric] = {'mean': mean, 'ci95': ci,
                                             'n': int(len(values))}
    return out


def main():
    summary = summarise(stream_level(load()))
    path = os.path.join(ROOT, 'results/reproduced_tables.json')
    with open(path, 'w') as f:
        json.dump(summary, f, indent=1)
    for table, topos in ((3, TOPOS[:2]), (4, TOPOS[2:])):
        print(f'\nTable {table}: ' + ' and '.join(topos)
              + ' (mean +/- 95% CI, n=30)')
        for topo in topos:
            for method in ('ffd', 'gnn', 'mlp'):
                cells = []
                for metric in METRICS:
                    s = summary[topo][method][metric]
                    cells.append(f"{s['mean']:.3f}+/-{s['ci95']:.3f}"
                                 if metric != 'energy_kw_tu'
                                 else f"{s['mean']:.0f}+/-{s['ci95']:.0f}")
                print(f"{topo:10s} {LABELS[method]:12s} " + '  '.join(cells))
    cog = summary['Cogentco']['gnn']
    print('\nCogentco GNN-PPO pooled seeds 11+12: '
          f"acceptance {cog['acceptance_ratio']['mean']:.3f}, "
          f"utilization {cog['utilization']['mean']:.3f}, "
          f"fragmentation {cog['fragmentation']['mean']:.4f}, "
          f"latency {cog['mean_latency_ms']['mean']:.2f} ms, "
          f"energy {cog['energy_kw_tu']['mean']:.0f} kW.tu, "
          f"SLA {cog['sla_violation_rate']['mean']:.3f}")
    print('Wrote', os.path.relpath(path, ROOT))


if __name__ == '__main__':
    main()
