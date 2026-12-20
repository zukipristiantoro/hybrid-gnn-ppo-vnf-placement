"""Plot training curves (episode return + acceptance, smoothed) from
train_log.csv files. Usage:
  python code/plot_curves.py <log1.csv> [log2.csv ...] --out plots/x.png
"""
import argparse
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd


def smooth(s, w=25):
    return s.rolling(w, min_periods=1, center=True).mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('logs', nargs='+')
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for path in args.logs:
        df = pd.read_csv(path)
        label = os.path.basename(os.path.dirname(path))
        axes[0].plot(df['episode'], smooth(df['return']), label=label)
        axes[1].plot(df['episode'], smooth(df['acceptance']), label=label)
    axes[0].set_xlabel('episode')
    axes[0].set_ylabel('episode return (smoothed)')
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.3)
    axes[1].set_xlabel('episode')
    axes[1].set_ylabel('acceptance ratio (smoothed)')
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fig.savefig(args.out, dpi=150)
    print(f'wrote {args.out}')


if __name__ == '__main__':
    main()
