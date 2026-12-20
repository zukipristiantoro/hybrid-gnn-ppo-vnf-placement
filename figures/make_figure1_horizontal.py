"""Figure 1 horizontal version, Alamsyah et al. RESTI style:
Start terminator -> stage boxes -> End terminator, full page width."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
import matplotlib.font_manager as fm
import os

fonts = {f.name for f in fm.fontManager.ttflist}
plt.rcParams['font.family'] = ('Liberation Serif'
                               if 'Liberation Serif' in fonts
                               else 'DejaVu Serif')

STAGES = [
    ("Problem\nFormulation", "MDP: state,\naction, reward"),
    ("Environment &\nDataset", "Topology Zoo;\nPoisson streams"),
    ("GNN-PPO\nArchitecture", "GNN + attention;\nactor–critic"),
    ("Agent\nTraining", "rollouts; GAE;\nPPO clipping"),
    ("Evaluation vs\nBaselines", "FFD; vanilla PPO;\nsix metrics"),
]

fig, ax = plt.subplots(figsize=(6.3, 1.25), dpi=300)
ax.set_xlim(0, 100)
ax.set_ylim(0, 20)
ax.axis('off')

term_w, box_w, gap = 5.8, 15.0, 2.0
total = 2 * term_w + 5 * box_w + 6 * gap
x = (100 - total) / 2
y0, bh = 4, 12

def terminator(x, label):
    ax.add_patch(FancyBboxPatch(
        (x, y0 + 2.5), term_w, bh - 5,
        boxstyle="round,pad=0,rounding_size=3.5",
        facecolor='white', edgecolor='black', linewidth=0.9))
    ax.text(x + term_w / 2, y0 + bh / 2, label, ha='center', va='center',
            fontsize=7)

def arrow(x_from, x_to):
    ax.add_patch(FancyArrowPatch(
        (x_from + 0.3, y0 + bh / 2), (x_to - 0.3, y0 + bh / 2),
        arrowstyle='-|>', mutation_scale=8, color='black', linewidth=0.9))

terminator(x, 'Start')
prev_end = x + term_w
x += term_w + gap
for title, sub in STAGES:
    arrow(prev_end, x)
    ax.add_patch(Rectangle((x, y0), box_w, bh, facecolor='white',
                           edgecolor='black', linewidth=0.9))
    ax.text(x + box_w / 2, y0 + bh - 3.4, title, ha='center', va='center',
            fontsize=7.0, fontweight='bold', linespacing=1.3)
    ax.text(x + box_w / 2, y0 + 3.2, sub, ha='center', va='center',
            fontsize=6.4, linespacing=1.3)
    prev_end = x + box_w
    x += box_w + gap
arrow(prev_end, x)
terminator(x, 'End')

out = ('/home/hatch/workspace/goals/beei-paper-q3-check/figures/'
       'figure1_research_framework_horizontal.png')
os.makedirs(os.path.dirname(out), exist_ok=True)
fig.savefig(out, dpi=300, bbox_inches='tight', pad_inches=0.08)
print('saved', out)
