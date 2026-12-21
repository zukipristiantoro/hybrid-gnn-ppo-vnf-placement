"""Summarise Phase 3 outputs + Phase 2 eval_all.csv.

Produces in experiments/phase3/results/:
- summary_all_methods.json: mean+-95% CI per topology x method
  (ffd, bfd, random, gnn, mlp) + Wilcoxon gnn vs each other method,
  stream-level values as in Phase 2 summarize.py.
- chain_length_acceptance.csv: acceptance by chain length 2-5 per
  topology x method (pooled over streams and model seeds).
- load_sensitivity_summary.json: acceptance/SLA mean+-CI per
  topology x method (gnn, mlp, ffd) x load scale 0.5/1/1.5/2
  (scale 1.0 from Phase 2 eval_all.csv).
- failure_analysis_numbers.json: derived quantities for the written
  failure analysis (energy per accepted request, etc.).
"""
import json
import os

import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
PHASE3 = os.path.dirname(HERE)
EXP = os.path.dirname(PHASE3)
RESULTS = os.path.join(PHASE3, 'results')
METRICS = ['acceptance_ratio', 'utilization', 'fragmentation',
           'mean_latency_ms', 'energy_kw_tu', 'sla_violation_rate']
TOPOS = ['Geant2012', 'Cogentco', 'Uunet', 'Abilene']


def mean_ci(v):
    v = np.asarray(v, dtype=float)
    m = float(v.mean())
    if len(v) < 2:
        return m, 0.0
    return m, float(stats.sem(v) * stats.t.ppf(0.975, len(v) - 1))


def stream_values(df, topo, method):
    dm = df[(df.topology == topo) & (df.method == method)]
    piv = dm.pivot_table(index='stream_seed', columns='model_seed',
                         values=METRICS, aggfunc='mean')
    return {k: piv[k].mean(axis=1).sort_index().values for k in METRICS}


def main():
    old = pd.read_csv(os.path.join(EXP, 'phase2', 'results',
                                   'eval_all.csv'))
    heur = pd.read_csv(os.path.join(RESULTS, 'eval_bfd_random.csv'))
    all_df = pd.concat([old, heur], ignore_index=True)

    summary = {}
    for topo in TOPOS:
        summary[topo] = {'methods': {}, 'wilcoxon_gnn_vs': {}}
        sv = {}
        for method in ('ffd', 'bfd', 'random', 'gnn', 'mlp'):
            sv[method] = stream_values(all_df, topo, method)
            summary[topo]['methods'][method] = {
                k: {'mean': mean_ci(v)[0], 'ci95': mean_ci(v)[1],
                    'n': int(len(v))}
                for k, v in sv[method].items()}
        for other in ('ffd', 'bfd', 'random', 'mlp'):
            summary[topo]['wilcoxon_gnn_vs'][other] = {}
            for k in METRICS:
                x, y = sv['gnn'][k], sv[other][k]
                try:
                    p = float(stats.wilcoxon(
                        x, y, zero_method='wilcox',
                        alternative='two-sided').pvalue)
                except ValueError:
                    p = 1.0
                summary[topo]['wilcoxon_gnn_vs'][other][k] = {
                    'p': p, 'significant': bool(p < 0.05),
                    'mean_diff': float(np.mean(x) - np.mean(y))}
    with open(os.path.join(RESULTS, 'summary_all_methods.json'),
              'w') as f:
        json.dump(summary, f, indent=2)

    # --- chain-length acceptance from per-request log ---
    log = pd.read_csv(os.path.join(RESULTS, 'per_request_log.csv'))
    rows = []
    for (topo, method, clen), d in log.groupby(
            ['topology', 'method', 'chain_len']):
        rows.append({'topology': topo, 'method': method,
                     'chain_len': int(clen), 'n_requests': len(d),
                     'n_accepted': int(d.accepted.sum()),
                     'acceptance': float(d.accepted.mean())})
    chain = pd.DataFrame(rows).sort_values(
        ['topology', 'method', 'chain_len'])
    chain.to_csv(os.path.join(RESULTS, 'chain_length_acceptance.csv'),
                 index=False)

    # --- load sensitivity ---
    load = pd.read_csv(os.path.join(RESULTS,
                                    'eval_load_sensitivity.csv'))
    base = old.copy()
    base['load_scale'] = 1.0
    load_all = pd.concat([load, base], ignore_index=True)
    lsum = {}
    for topo in TOPOS:
        lsum[topo] = {}
        for method in ('gnn', 'mlp', 'ffd'):
            lsum[topo][method] = {}
            for scale in (0.5, 1.0, 1.5, 2.0):
                dm = load_all[(load_all.topology == topo)
                              & (load_all.method == method)
                              & (load_all.load_scale == scale)]
                if dm.empty:
                    continue  # scope limit: not run (see run_phase3)
                piv = dm.pivot_table(index='stream_seed',
                                     columns='model_seed',
                                     values=['acceptance_ratio',
                                             'sla_violation_rate',
                                             'mean_latency_ms',
                                             'energy_kw_tu'],
                                     aggfunc='mean')
                entry = {}
                for k in piv.columns.get_level_values(0).unique():
                    v = piv[k].mean(axis=1).sort_index().values
                    entry[k] = {'mean': mean_ci(v)[0],
                                'ci95': mean_ci(v)[1], 'n': int(len(v))}
                lsum[topo][method][str(scale)] = entry
    with open(os.path.join(RESULTS, 'load_sensitivity_summary.json'),
              'w') as f:
        json.dump(lsum, f, indent=2)

    # --- failure-analysis derived numbers ---
    fail = {}
    for topo in TOPOS:
        fail[topo] = {}
        for method in ('ffd', 'bfd', 'random', 'gnn', 'mlp'):
            dm = all_df[(all_df.topology == topo)
                        & (all_df.method == method)]
            # stream-level energy per accepted request
            piv_e = dm.pivot_table(index='stream_seed',
                                   columns='model_seed',
                                   values='energy_kw_tu',
                                   aggfunc='mean').mean(axis=1)
            piv_a = dm.pivot_table(index='stream_seed',
                                   columns='model_seed',
                                   values='n_accepted',
                                   aggfunc='mean').mean(axis=1)
            epa = (piv_e / piv_a).values
            fail[topo][method] = {
                'energy_per_accepted_kw_tu': {
                    'mean': mean_ci(epa)[0], 'ci95': mean_ci(epa)[1]},
                'mean_n_requests': float(
                    dm.groupby('stream_seed')['n_requests']
                    .mean().mean()),
                'mean_n_accepted': float(piv_a.mean())}
    with open(os.path.join(RESULTS, 'failure_analysis_numbers.json'),
              'w') as f:
        json.dump(fail, f, indent=2)

    for topo in TOPOS:
        print(f'\n=== {topo} acceptance (mean+-CI) ===')
        for method in ('ffd', 'bfd', 'random', 'gnn', 'mlp'):
            v = summary[topo]['methods'][method]['acceptance_ratio']
            print(f"  {method:>7} {v['mean']:.3f} +- {v['ci95']:.3f}")
    print('\nchain-length acceptance:')
    print(chain.to_string(index=False))
    print('\nload sensitivity acceptance:')
    for topo in TOPOS:
        for method in ('gnn', 'mlp', 'ffd'):
            cells = '  '.join(
                f"{s}x:{lsum[topo][method][str(s)]['acceptance_ratio']['mean']:.3f}"
                if str(s) in lsum[topo][method] else f'{s}x:n/a'
                for s in (0.5, 1.0, 1.5, 2.0))
            print(f'  {topo:>9} {method:>4} {cells}')


if __name__ == '__main__':
    main()
