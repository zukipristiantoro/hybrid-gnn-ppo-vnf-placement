import json, os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
os.chdir(ROOT)
METRICS = ['acceptance_ratio', 'utilization', 'fragmentation',
           'mean_latency_ms', 'energy_kw_tu', 'sla_violation_rate']
load = pd.read_csv('experiments/phase3/results/eval_load_sensitivity.csv')
s11 = load[(load.topology == 'Cogentco') & (load.method == 'gnn')].copy()
# 1x seed11 from phase2 eval subset streams 101-115 if not in load csv
eval_all = pd.read_csv('experiments/phase2/results/eval_all.csv')
print('eval_all cols', list(eval_all.columns))
s12_parts = []
for scale in (0.5, 1.5, 2.0):
    d = pd.read_csv(f'experiments/phase4/results/load_cogentco_gnn_s12_{scale}.csv')
    s12_parts.append(d)
s12_1x = pd.read_csv('experiments/phase4/results/eval_cogentco_gnn_s12.csv')
s12_1x = s12_1x[s12_1x.stream_seed.between(101, 115)].copy()
s12_1x['load_scale'] = 1.0
s12_parts.append(s12_1x)
s12 = pd.concat(s12_parts, ignore_index=True)
s12.to_csv('experiments/phase4/results/load_cogentco_gnn_s12_all.csv', index=False)

# seed11 1x subset
s11_1x = eval_all[(eval_all.topology == 'Cogentco') & (eval_all.method == 'gnn')
                   & (eval_all.stream_seed.between(101, 115))].copy()
if 'load_scale' not in s11_1x: s11_1x['load_scale'] = 1.0
s11 = pd.concat([s11, s11_1x], ignore_index=True)

def summ(df):
    out = {}
    for scale, g in df.groupby('load_scale'):
        out[str(float(scale))] = {}
        for m in METRICS:
            v = g[m].astype(float)
            ci = stats.t.ppf(0.975, len(v)-1) * v.std(ddof=1) / np.sqrt(len(v))
            out[str(float(scale))][m] = {'mean': float(v.mean()), 'ci95': float(ci), 'n': int(len(v))}
    return out

# stream-level pool: mean of two seeds per stream/scale
merged = s11.merge(s12, on=['stream_seed', 'load_scale'], suffixes=('_s11', '_s12'))
assert len(merged) == 60, len(merged)
pooled = merged[['stream_seed', 'load_scale']].copy()
for m in METRICS:
    pooled[m] = (merged[m + '_s11'] + merged[m + '_s12']) / 2
pooled.to_csv('experiments/phase4/results/load_cogentco_gnn_pooled.csv', index=False)
result = {'seed11': summ(s11), 'seed12': summ(s12), 'pooled': summ(pooled)}
json.dump(result, open('experiments/phase4/results/load_cogentco_pooled_summary.json', 'w'), indent=1)
for scale in ('0.5', '1.0', '1.5', '2.0'):
    print(scale, {k: (round(result[k][scale]['acceptance_ratio']['mean'], 4),
                      round(result[k][scale]['sla_violation_rate']['mean'], 4))
                  for k in result})

# Figure 7 pooled Cogentco, others unchanged from LOAD json
LOAD = json.load(open('experiments/phase3/results/load_sensitivity_summary.json'))
for scale in ('0.5', '1.0', '1.5', '2.0'):
    LOAD['Cogentco']['gnn'][scale] = result['pooled'][scale]
plt.rcParams.update({'font.family': 'serif',
    'font.serif': ['Liberation Serif', 'Times New Roman', 'DejaVu Serif'],
    'axes.linewidth': 0.8})
TOPOS = ['Geant2012', 'Cogentco', 'Uunet', 'Abilene']
LABELS = {'ffd': 'FFD', 'mlp': 'Vanilla PPO', 'gnn': 'GNN-PPO'}
COLORS = {'ffd': '#E69F00', 'mlp': '#CC79A7', 'gnn': '#0072B2'}
fs = 9
fig, axes = plt.subplots(1, 4, figsize=(6.3, 6.3 * 0.36), sharey=True)
scales = [0.5, 1.0, 1.5, 2.0]
styles = {'gnn': ('o', '-'), 'mlp': ('D', '--'), 'ffd': ('s', ':')}
handles = {}
for ax, topo in zip(axes, TOPOS):
    for method, (mk, ls) in styles.items():
        if str(0.5) not in LOAD[topo][method]:
            continue
        means = [LOAD[topo][method][str(s)]['acceptance_ratio']['mean'] for s in scales]
        cis = [LOAD[topo][method][str(s)]['acceptance_ratio']['ci95'] for s in scales]
        handles[method] = ax.errorbar(scales, means, yerr=cis, marker=mk, ls=ls,
                           color=COLORS[method], capsize=3, lw=1.4, ms=5,
                           label=LABELS[method])
    ax.set_title(topo, fontsize=fs); ax.set_xlabel('Load scale', fontsize=fs)
    ax.tick_params(labelsize=fs - 1); ax.spines[['top', 'right']].set_visible(False)
    ax.grid(True, color='0.85', linewidth=0.5)
axes[0].set_ylabel('Acceptance ratio', fontsize=fs)
fig.legend([handles[m] for m in ('gnn', 'mlp', 'ffd')],
           [LABELS[m] for m in ('gnn', 'mlp', 'ffd')],
           fontsize=fs - 1, frameon=False, ncol=3, loc='upper center',
           bbox_to_anchor=(0.5, 1.08), handlelength=1.8, columnspacing=1.2)
fig.tight_layout(pad=0.4)
fig.savefig('figures/figure7_load_sensitivity_color_full.png', dpi=300, bbox_inches='tight')
print('figure7 regenerated')
