"""Figure 2 draft: GNN-PPO architecture block diagram, full width,
same style as Figure 1."""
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

fig, ax = plt.subplots(figsize=(6.3, 2.0), dpi=300)
ax.set_xlim(0, 100)
ax.set_ylim(0, 32)
ax.axis('off')


def box(x, y, w, h, title, sub):
    ax.add_patch(Rectangle((x, y), w, h, facecolor='white',
                           edgecolor='black', linewidth=0.9))
    ax.text(x + w / 2, y + h - 4.2, title, ha='center', va='center',
            fontsize=7.3, fontweight='bold', linespacing=1.3)
    ax.text(x + w / 2, y + 4.0, sub, ha='center', va='center',
            fontsize=6.4, linespacing=1.3)


def arrow(x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch(
        (x1, y1), (x2, y2), arrowstyle='-|>', mutation_scale=8,
        color='black', linewidth=0.9))


# main chain y centre 16, box h 15
y, h, w, gap = 8.5, 15, 16.8, 2.8
chain = [
    ("NFVI State\nGraph $S_t$", "nodes, links,\nresidual resources"),
    ("GNN\nEncoder", "3 message-passing\nlayers, hidden 128"),
    ("Attention\nLayer", "4 heads; candidate\nnode weighting"),
    ("Aggregation", "fixed-length state\nembedding $e_t$"),
]
x = 1.0
centres = []
for title, sub in chain:
    box(x, y, w, h, title, sub)
    centres.append(x + w)
    x += w + gap
for i in range(3):
    arrow(centres[i] + 0.3, 16, centres[i] + gap - 0.3, 16)

# actor / critic heads stacked at right
hx, hw, hh = x, 16.8, 13.5
box(hx, 17.5, hw, hh, "Actor Head $\\pi_\\theta$",
    "placement action\n$A_t$ (node choice)")
box(hx, 1.0, hw, hh, "Critic Head $V_\\varphi$",
    "state value\nestimate")
# elbow arrows from aggregation right edge centre to each head left centre
agg_right = centres[3]
for hy in (17.5 + hh / 2, 1.0 + hh / 2):
    ax.plot([agg_right + 0.3, agg_right + gap / 2, agg_right + gap / 2],
            [16, 16, hy], color='black', linewidth=0.9)
    arrow(agg_right + gap / 2, hy, hx - 0.3, hy)

out = ('/home/hatch/workspace/goals/beei-paper-q3-check/figures/'
       'figure2_gnn_ppo_architecture.png')
os.makedirs(os.path.dirname(out), exist_ok=True)
fig.savefig(out, dpi=300, bbox_inches='tight', pad_inches=0.06)
print('saved', out)
