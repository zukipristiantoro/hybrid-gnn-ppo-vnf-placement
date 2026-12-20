"""Phase 1 runner: FFD baseline on real Topology Zoo substrates.

For each topology: build the substrate once (fixed seed), then run
10 independent runs (request-stream seeds 1..10 from config.yaml).
Saves per-run metrics to results/ffd_results.csv and a summary JSON.
"""
import json
import os
import sys

import numpy as np
import yaml
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from code.topology import load_zoo_gml
from code.simulator import Substrate, generate_requests, run_simulation
from code.ffd import place_ffd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def mean_ci(values, conf=0.95):
    v = np.asarray(values, dtype=float)
    m = float(v.mean())
    if len(v) < 2:
        return m, 0.0
    se = stats.sem(v)
    h = se * stats.t.ppf((1 + conf) / 2.0, len(v) - 1)
    return m, float(h)


def main():
    with open(os.path.join(BASE, 'code', 'config.yaml')) as f:
        cfg = yaml.safe_load(f)
    os.makedirs(os.path.join(BASE, 'results'), exist_ok=True)
    topologies = ['Geant2012', 'Cogentco', 'Uunet', 'Abilene']
    metric_keys = ['acceptance_ratio', 'utilization', 'fragmentation',
                   'mean_latency_ms', 'energy_kw_tu', 'sla_violation_rate']
    rows = []
    summary = {}
    for topo in topologies:
        g = load_zoo_gml(os.path.join(BASE, 'data', f'{topo}.gml'))
        per_run = []
        for seed in cfg['run_seeds']:
            sub = Substrate(g, cfg, cfg['seed_base'])
            reqs = generate_requests(sub, cfg, n_target=10000, seed=seed)
            res = run_simulation(sub, reqs, place_ffd, cfg)
            res['topology'] = topo
            res['seed'] = seed
            per_run.append(res)
            rows.append(res)
            print(f"{topo} seed={seed}: n={res['n_requests']} acc={res['acceptance_ratio']:.3f} "
                  f"util={res['utilization']:.3f} frag={res['fragmentation']:.3f} "
                  f"lat={res['mean_latency_ms']:.2f}ms energy={res['energy_kw_tu']:.1f}kWtu "
                  f"sla={res['sla_violation_rate']:.3f}")
        summary[topo] = {
            'nodes': g.number_of_nodes(), 'edges': g.number_of_edges(),
            'n_runs': len(per_run),
            'n_requests_mean': float(np.mean([r['n_requests'] for r in per_run])),
            'metrics': {k: {'mean': mean_ci([r[k] for r in per_run])[0],
                            'ci95': mean_ci([r[k] for r in per_run])[1]}
                        for k in metric_keys},
        }
    import csv
    with open(os.path.join(BASE, 'results', 'ffd_results.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['topology', 'seed', 'n_requests',
                                          'n_accepted'] + metric_keys +
                           ['util_cpu', 'util_mem', 'mean_power_w',
                            'mean_active_nodes'])
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, '') for k in w.fieldnames})
    with open(os.path.join(BASE, 'results', 'ffd_summary.json'), 'w') as f:
        json.dump(summary, f, indent=2)
    print('\n=== SUMMARY (mean +- 95% CI, 10 runs) ===')
    for topo, s in summary.items():
        print(f"\n{topo} ({s['nodes']} nodes, {s['edges']} edges, "
              f"~{s['n_requests_mean']:.0f} req/run)")
        for k, v in s['metrics'].items():
            print(f"  {k:20s} {v['mean']:.4f} +- {v['ci95']:.4f}")


if __name__ == '__main__':
    main()
