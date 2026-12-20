"""Aggregate results/eval_all.csv into the paper's results tables:
mean +- 95% CI per method per topology (n=30 stream-level values;
an RL stream-level value is the mean over the trained model seeds),
plus paired Wilcoxon signed-rank tests (alpha=0.05) per metric per
topology: GNN-PPO vs FFD, MLP vs FFD, GNN-PPO vs MLP.

Usage: python code/summarize.py [eval_csv] [out_json]
"""
import json
import sys

import numpy as np
import pandas as pd
from scipy import stats

METRICS = ['acceptance_ratio', 'utilization', 'fragmentation',
           'mean_latency_ms', 'energy_kw_tu', 'sla_violation_rate']


def mean_ci(v, conf=0.95):
    v = np.asarray(v, dtype=float)
    m = float(v.mean())
    if len(v) < 2:
        return m, 0.0
    se = stats.sem(v)
    return m, float(se * stats.t.ppf((1 + conf) / 2.0, len(v) - 1))


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else \
        'results/eval_all.csv'
    out = sys.argv[2] if len(sys.argv) > 2 else 'results/summary.json'
    df = pd.read_csv(path)
    summary = {}
    for topo, dtop in df.groupby('topology'):
        # stream-level values: RL -> mean over model seeds per stream
        stream_vals = {}
        for method, dm in dtop.groupby('method'):
            piv = dm.pivot_table(index='stream_seed', columns='model_seed',
                                 values=METRICS, aggfunc='mean')
            sv = {}
            for k in METRICS:
                sv[k] = piv[k].mean(axis=1).sort_index().values
            stream_vals[method] = sv
        summary[topo] = {'methods': {}, 'wilcoxon': {}}
        for method, sv in stream_vals.items():
            summary[topo]['methods'][method] = {
                k: {'mean': mean_ci(v)[0], 'ci95': mean_ci(v)[1],
                    'n': len(v)}
                for k, v in sv.items()}
        for a, b in (('gnn', 'ffd'), ('mlp', 'ffd'), ('gnn', 'mlp')):
            if a not in stream_vals or b not in stream_vals:
                continue
            for k in METRICS:
                x, y = stream_vals[a][k], stream_vals[b][k]
                try:
                    w = stats.wilcoxon(x, y, zero_method='wilcox',
                                       alternative='two-sided')
                    p = float(w.pvalue)
                except ValueError:
                    p = 1.0  # all differences zero
                summary[topo]['wilcoxon'][f'{a}_vs_{b}'] = \
                    summary[topo]['wilcoxon'].get(f'{a}_vs_{b}', {})
                summary[topo]['wilcoxon'][f'{a}_vs_{b}'][k] = {
                    'p': p, 'significant': bool(p < 0.05),
                    'mean_diff': float(np.mean(x) - np.mean(y))}
    with open(out, 'w') as f:
        json.dump(summary, f, indent=2)
    for topo, s in summary.items():
        print(f"\n=== {topo} (mean +- 95% CI, n=30 streams) ===")
        print(f"{'metric':>18} " +
              '  '.join(f"{m:>18}" for m in s['methods']))
        for k in METRICS:
            cells = []
            for m in s['methods']:
                v = s['methods'][m][k]
                cells.append(f"{v['mean']:>8.4f}+-{v['ci95']:<8.4f}")
            print(f"{k:>18} " + '  '.join(cells))
        print('Wilcoxon p-values (gnn vs ffd / mlp vs ffd / gnn vs mlp):')
        for k in METRICS:
            ps = []
            for pair in ('gnn_vs_ffd', 'mlp_vs_ffd', 'gnn_vs_mlp'):
                d = s['wilcoxon'].get(pair, {}).get(k)
                ps.append(f"{d['p']:.4f}{'*' if d and d['significant'] else ''}"
                          if d else '  n/a  ')
            print(f"  {k:>18} " + '  '.join(f"{p:>9}" for p in ps))
    print(f"\nWrote {out}")


if __name__ == '__main__':
    main()
