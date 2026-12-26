"""Regenerate manuscript Figures 4-7 with pooled Cogentco GNN-PPO.

Supersedes code/phase3/make_figures_phase3.py, whose summary input
reported Cogentco GNN-PPO from training seed 11 only (acceptance 0.375).
This script derives Figures 4-6 from code/reproduce_tables.py pooling
(Cogentco seeds 11+12, acceptance 0.452) and Figure 7 from the pooled
load files in results/phase4/ plus results/phase3/.

Run from the repository root:
    python figures/make_figures_4_7.py
Writes figures/figure4.png ... figure7.png (300 dpi).
"""
import json
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'code'))
from reproduce_tables import load, stream_level, summarise, TOPOS, METHODS, LABELS  # noqa: E402

COLORS = {'ffd': '#7f7f7f', 'bfd': '#bcbd22', 'random': '#e377c2',
          'mlp': '#ff7f0e', 'gnn': '#1f77b4'}
SUMMARY = summarise(stream_level(load()))


def grouped(ax, metric, ylabel):
    x = np.arange(len(TOPOS)); w = 0.16
    for j, method in enumerate(METHODS):
        means = [SUMMARY[t][method][metric]['mean'] for t in TOPOS]
        cis = [SUMMARY[t][method][metric]['ci95'] for t in TOPOS]
        ax.bar(x + (j - 2) * w, means, w, yerr=cis, capsize=2,
               label=LABELS[method], color=COLORS[method],
               edgecolor='black', linewidth=0.5)
    ax.set_xticks(x); ax.set_xticklabels(TOPOS)
    ax.set_ylabel(ylabel); ax.legend(ncol=5, fontsize=8, frameon=False)
    ax.spines[['top', 'right']].set_visible(False)


def save(fig, name):
    fig.tight_layout(pad=0.4)
    fig.savefig(os.path.join(ROOT, 'figures', name), dpi=300)
    plt.close(fig); print(name)


def main():
    fig, ax = plt.subplots(figsize=(6.3, 2.6))
    grouped(ax, 'acceptance_ratio', 'Acceptance ratio')
    save(fig, 'figure4.png')

    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.6))
    grouped(axes[0], 'mean_latency_ms', 'Mean latency (ms)')
    grouped(axes[1], 'sla_violation_rate', 'SLA violation rate')
    save(fig, 'figure5.png')

    fig, ax = plt.subplots(figsize=(6.3, 2.8))
    for method in METHODS:
        xs = [SUMMARY[t][method]['energy_kw_tu']['mean'] for t in TOPOS]
        ys = [SUMMARY[t][method]['acceptance_ratio']['mean'] for t in TOPOS]
        ax.scatter(xs, ys, label=LABELS[method], color=COLORS[method],
                   edgecolor='black')
        if method == 'gnn':
            for t, xv, yv in zip(TOPOS, xs, ys):
                ax.annotate(t, (xv, yv), fontsize=8,
                            xytext=(3, 3), textcoords='offset points')
    ax.set_xscale('log'); ax.set_xlabel('Energy (kW.tu, log scale)')
    ax.set_ylabel('Acceptance ratio')
    ax.legend(ncol=5, fontsize=8, frameon=False)
    ax.spines[['top', 'right']].set_visible(False)
    save(fig, 'figure6.png')

    # Figure 7: load sensitivity. Cogentco pooled two seeds, 15 streams,
    # GNN-PPO and FFD only; Uunet GNN-PPO/FFD; vanilla PPO Geant/Abilene.
    pooled = pd.read_csv(os.path.join(
        ROOT, 'results/phase4/load_cogentco_gnn_pooled.csv'))
    load_df = pd.read_csv(os.path.join(
        ROOT, 'results/phase3/eval_load_sensitivity.csv'))
    fig, axes = plt.subplots(1, 4, figsize=(6.3, 2.4), sharey=True)
    for ax, topo in zip(axes, TOPOS):
        for method in ('gnn', 'mlp', 'ffd'):
            if topo == 'Cogentco' and method == 'gnn':
                sub = pooled.groupby('load_scale')['acceptance_ratio'].mean()
            else:
                sub = (load_df[(load_df.topology == topo)
                               & (load_df.method == method)]
                       .groupby(['load_scale', 'stream_seed'])
                       ['acceptance_ratio'].mean()
                       .groupby('load_scale').mean())
            if len(sub):
                ax.plot(sub.index, sub.values, marker='o',
                        label=LABELS[method], color=COLORS[method])
        ax.set_title(topo, fontsize=9); ax.set_xlabel('Load scale')
        ax.spines[['top', 'right']].set_visible(False)
    axes[0].set_ylabel('Acceptance ratio')
    axes[0].legend(fontsize=7, frameon=False)
    save(fig, 'figure7.png')


if __name__ == '__main__':
    main()
