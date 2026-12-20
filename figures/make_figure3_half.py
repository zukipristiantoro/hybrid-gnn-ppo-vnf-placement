"""Figure 3 half-width (one column) stacked variant for comparison."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle
import matplotlib.font_manager as fm
import os

fonts = {f.name for f in fm.fontManager.ttflist}
plt.rcParams['font.family'] = ('Liberation Serif'
                               if 'Liberation Serif' in fonts
                               else 'DejaVu Serif')

fig, ax = plt.subplots(figsize=(3.1, 4.35), dpi=300)
ax.set_xlim(0, 100)
ax.set_ylim(0, 144)
ax.axis('off')


def container(x, y, w, h, title):
    ax.add_patch(Rectangle((x, y), w, h, facecolor='white',
                           edgecolor='black', linewidth=1.1))
    ax.text(x + w / 2, y + h - 5, title, ha='center', va='center',
            fontsize=8.5, fontweight='bold')


def box(x, y, w, h, title, sub, title_dy=4.6, sub_dy=5.4):
    ax.add_patch(Rectangle((x, y), w, h, facecolor='white',
                           edgecolor='black', linewidth=0.9))
    ax.text(x + w / 2, y + h - title_dy, title, ha='center', va='center',
            fontsize=8, fontweight='bold', linespacing=1.3)
    ax.text(x + w / 2, y + sub_dy, sub, ha='center', va='center',
            fontsize=7, linespacing=1.35)


# Agent container (top): y 84..138
container(2, 84, 96, 58, 'GNN-PPO Agent (PyTorch)')
box(7, 114, 86, 19, 'GNN Encoder Module',
    'message passing + attention;\nstate embedding $e_t$')
box(7, 89, 86, 19, 'PPO Agent Module',
    'actor–critic networks;\ntraining loop (Algorithm 1)')
ax.add_patch(FancyArrowPatch((50, 113.5), (50, 108.8), arrowstyle='-|>',
                             mutation_scale=8, color='black', linewidth=0.9))

# interaction arrows between containers: y 66..84
ax.add_patch(FancyArrowPatch((30, 83.5), (30, 66.8), arrowstyle='-|>',
                             mutation_scale=9, color='black', linewidth=1.0))
ax.text(27, 75, 'placement\naction $A_t$', ha='right', va='center',
        fontsize=7, linespacing=1.3)
ax.add_patch(FancyArrowPatch((62, 66.8), (62, 83.5), arrowstyle='-|>',
                             mutation_scale=9, color='black', linewidth=1.0))
ax.text(65, 75, 'next state $S_{t+1}$,\nreward $r_t$', ha='left',
        va='center', fontsize=7, linespacing=1.3)

# Environment container (bottom): y 2..66
container(2, 2, 96, 64, 'Simulator Environment (VNFEnv)')
box(7, 44, 86, 13.5, 'Substrate Topologies', 'Internet Topology Zoo', 4.0, 3.6)
box(7, 28.5, 86, 13.5, 'Request Stream', 'synthetic Poisson arrivals', 4.0, 3.6)
box(7, 5, 86, 21.5, 'Placement and Routing',
    'k = 5 paths, Dijkstra fallback;\nrollback, feasibility masking')

out = ('/home/hatch/workspace/goals/beei-paper-q3-check/figures/'
       'figure3_system_implementation_half.png')
os.makedirs(os.path.dirname(out), exist_ok=True)
fig.savefig(out, dpi=300, bbox_inches='tight', pad_inches=0.06)
print('saved', out)
