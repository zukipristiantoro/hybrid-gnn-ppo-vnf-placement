"""Figure 3 draft: GNN-PPO agent interacting with simulator
environment, full width, same style as Figures 1-2."""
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

fig, ax = plt.subplots(figsize=(6.3, 2.75), dpi=300)
ax.set_xlim(0, 100)
ax.set_ylim(0, 44)
ax.axis('off')


def container(x, y, w, h, title):
    ax.add_patch(Rectangle((x, y), w, h, facecolor='white',
                           edgecolor='black', linewidth=1.1))
    ax.text(x + w / 2, y + h - 3.2, title, ha='center', va='center',
            fontsize=8, fontweight='bold')


def box(x, y, w, h, title, sub):
    ax.add_patch(Rectangle((x, y), w, h, facecolor='white',
                           edgecolor='black', linewidth=0.9))
    ax.text(x + w / 2, y + h - 3.0, title, ha='center', va='center',
            fontsize=7.3, fontweight='bold', linespacing=1.3)
    ax.text(x + w / 2, y + 2.9, sub, ha='center', va='center',
            fontsize=6.4, linespacing=1.3)


# Agent container (left)
container(1, 2, 38, 40, 'GNN-PPO Agent (PyTorch)')
box(4, 24, 32, 13, 'GNN Encoder Module',
    'message passing + attention;\nstate embedding $e_t$')
box(4, 6, 32, 13, 'PPO Agent Module',
    'actor–critic networks;\ntraining loop (Algorithm 1)')
ax.add_patch(FancyArrowPatch((20, 23.7), (20, 19.6), arrowstyle='-|>',
                             mutation_scale=8, color='black', linewidth=0.9))

# Environment container (right)
container(61, 2, 38, 40, 'Simulator Environment (VNFEnv)')
box(64, 26, 32, 9.5, 'Substrate Topologies',
    'Internet Topology Zoo')
box(64, 15, 32, 9.5, 'Request Stream',
    'synthetic Poisson arrivals')
box(64, 4, 32, 9.5, 'Placement and Routing',
    'k = 5 paths, Dijkstra fallback;\nrollback, feasibility masking')

# interaction arrows
ax.add_patch(FancyArrowPatch((39.4, 30), (60.6, 30), arrowstyle='-|>',
                             mutation_scale=9, color='black', linewidth=1.0))
ax.text(50, 32.6, 'placement\naction $A_t$', ha='center', va='center',
        fontsize=6.8, linespacing=1.3)
ax.add_patch(FancyArrowPatch((60.6, 14), (39.4, 14), arrowstyle='-|>',
                             mutation_scale=9, color='black', linewidth=1.0))
ax.text(50, 10.6, 'next state $S_{t+1}$,\nreward $r_t$', ha='center',
        va='center', fontsize=6.8, linespacing=1.3)

out = ('/home/hatch/workspace/goals/beei-paper-q3-check/figures/'
       'figure3_system_implementation.png')
os.makedirs(os.path.dirname(out), exist_ok=True)
fig.savefig(out, dpi=300, bbox_inches='tight', pad_inches=0.06)
print('saved', out)
