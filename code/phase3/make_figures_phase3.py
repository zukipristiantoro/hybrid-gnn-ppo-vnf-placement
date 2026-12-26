"""SUPERSEDED by figures/make_figures_4_7.py (pooled Cogentco).
Kept for provenance; its summary input is Cogentco seed-11 only.

Phase 3 result figures (grayscale, serif, booktabs-paper style).

Figure 4: grouped bar acceptance ratio per topology, all 5 methods,
          error bars = 95% CI.
Figure 5: grouped bars mean latency (left) and SLA violation rate
          (right) per topology, all 5 methods, 95% CI error bars.
Figure 6: scatter energy (kW.tu, log x) vs acceptance per
          topology x method (means), marker per method.
Figure 7: acceptance vs load scale (0.5/1/1.5/2) lines per topology
          for GNN-PPO / vanilla PPO / FFD, 95% CI error bars.

Each figure saved at half-column width (~3.1 in, *_half.png) and full
text width (~6.3 in, *_full.png), 300 dpi, in figures/.
Data: experiments/phase3/results/summary_all_methods.json and
load_sensitivity_summary.json (themselves from run CSVs).
"""
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PHASE3 = os.path.dirname(HERE)
WORKSPACE = os.path.dirname(os.path.dirname(PHASE3))
FIGDIR = os.path.join(WORKSPACE, 'figures')
RESULTS = os.path.join(PHASE3, 'results')

plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Liberation Serif', 'Times New Roman', 'DejaVu Serif'],
    'axes.linewidth': 0.8,
    'xtick.direction': 'out', 'ytick.direction': 'out',
})
TOPOS = ['Geant2012', 'Cogentco', 'Uunet', 'Abilene']
METHODS = ['ffd', 'bfd', 'random', 'mlp', 'gnn']
LABELS = {'ffd': 'FFD', 'bfd': 'BFD', 'random': 'Random Fit',
          'mlp': 'Vanilla PPO', 'gnn': 'GNN-PPO'}
GRAYS = {'ffd': '0.85', 'bfd': '0.65', 'random': '0.45',
         'mlp': '0.25', 'gnn': '0.0'}
HATCHES = {'ffd': '', 'bfd': '///', 'random': '\\\\\\',
           'mlp': '...', 'gnn': ''}

with open(os.path.join(RESULTS, 'summary_all_methods.json')) as f:
    SUMMARY = json.load(f)
with open(os.path.join(RESULTS, 'load_sensitivity_summary.json')) as f:
    LOAD = json.load(f)


def grouped_bars(ax, metric, ylabel, fs):
    x = np.arange(len(TOPOS))
    w = 0.16
    for j, method in enumerate(METHODS):
        means = [SUMMARY[t]['methods'][method][metric]['mean']
                 for t in TOPOS]
        cis = [SUMMARY[t]['methods'][method][metric]['ci95']
               for t in TOPOS]
        ax.bar(x + (j - 2) * w, means, w, yerr=cis, capsize=2,
               error_kw={'lw': 0.7}, label=LABELS[method],
               color=GRAYS[method], hatch=HATCHES[method],
               edgecolor='black', linewidth=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(TOPOS, fontsize=fs)
    ax.set_ylabel(ylabel, fontsize=fs)
    ax.tick_params(labelsize=fs)
    ax.spines[['top', 'right']].set_visible(False)
    ax.yaxis.grid(True, color='0.85', linewidth=0.5)
    ax.set_axisbelow(True)


def save(fig, name):
    fig.tight_layout(pad=0.4)
    for suffix in ('half', 'full'):
        pass
    fig.savefig(os.path.join(FIGDIR, name), dpi=300)
    plt.close(fig)
    print(name)


def make(fig_w, suffix, fs):
    # Figure 4
    fig, ax = plt.subplots(figsize=(fig_w, fig_w * 0.62))
    grouped_bars(ax, 'acceptance_ratio', 'Acceptance ratio', fs)
    ax.set_ylim(0, 1.08)
    ax.legend(fontsize=fs - 1, frameon=False, ncol=3,
              loc='upper left', handlelength=1.4)
    save(fig, f'figure4_acceptance_{suffix}.png')
    # Figure 5
    fig, axes = plt.subplots(1, 2, figsize=(fig_w, fig_w * 0.58))
    grouped_bars(axes[0], 'mean_latency_ms', 'Mean latency (ms)', fs)
    grouped_bars(axes[1], 'sla_violation_rate', 'SLA violation rate', fs)
    axes[0].legend(fontsize=fs - 1, frameon=False, handlelength=1.4)
    save(fig, f'figure5_latency_sla_{suffix}.png')
    # Figure 6
    fig, ax = plt.subplots(figsize=(fig_w, fig_w * 0.62))
    markers = {'ffd': 's', 'bfd': '^', 'random': 'v', 'mlp': 'D',
               'gnn': 'o'}
    for method in METHODS:
        xs = [SUMMARY[t]['methods'][method]['energy_kw_tu']['mean']
              for t in TOPOS]
        ys = [SUMMARY[t]['methods'][method]['acceptance_ratio']['mean']
              for t in TOPOS]
        ax.scatter(xs, ys, marker=markers[method], s=42,
                   facecolor=GRAYS[method], edgecolor='black',
                   linewidth=0.7, label=LABELS[method], zorder=3)
        for t, xv, yv in zip(TOPOS, xs, ys):
            ax.annotate(t, (xv, yv), fontsize=fs - 2,
                        xytext=(3, 3), textcoords='offset points')
    ax.set_xscale('log')
    ax.set_xlabel('Energy consumption (kW·tu, log scale)', fontsize=fs)
    ax.set_ylabel('Acceptance ratio', fontsize=fs)
    ax.tick_params(labelsize=fs)
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(True, color='0.85', linewidth=0.5)
    ax.legend(fontsize=fs - 1, frameon=True, framealpha=0.9, handlelength=1.2, loc='center', bbox_to_anchor=(0.42, 0.30))
    save(fig, f'figure6_energy_tradeoff_{suffix}.png')
    # Figure 7
    fig, axes = plt.subplots(1, 4, figsize=(fig_w, fig_w * 0.42),
                             sharey=True)
    scales = [0.5, 1.0, 1.5, 2.0]
    styles = {'gnn': ('o', '-', '0.0'), 'mlp': ('D', '--', '0.35'),
              'ffd': ('s', ':', '0.55')}
    for ax, topo in zip(axes, TOPOS):
        for method, (mk, ls, col) in styles.items():
            if str(0.5) not in LOAD[topo][method]:
                continue  # scope limit: not run for this topology
            means = [LOAD[topo][method][str(s)]['acceptance_ratio']
                     ['mean'] for s in scales]
            cis = [LOAD[topo][method][str(s)]['acceptance_ratio']
                   ['ci95'] for s in scales]
            ax.errorbar(scales, means, yerr=cis, marker=mk, ls=ls,
                        color=col, capsize=2, lw=1.1, ms=4,
                        label=LABELS[method])
        ax.set_title(topo, fontsize=fs)
        ax.set_xlabel('Load scale', fontsize=fs)
        ax.tick_params(labelsize=fs - 1)
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(True, color='0.85', linewidth=0.5)
    axes[0].set_ylabel('Acceptance ratio', fontsize=fs)
    axes[0].legend(fontsize=fs - 1, frameon=False, handlelength=1.6)
    save(fig, f'figure7_load_sensitivity_{suffix}.png')


if __name__ == '__main__':
    make(3.1, 'half', 7.5)
    make(6.3, 'full', 9)
