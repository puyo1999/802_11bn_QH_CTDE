"""Graphical abstract for Paper 4 (Computer Networks submission).

Numbers are the ones stated in the abstract of the manuscript:
retention kappa 99.9% (imitation only) and 76.1% (RL only) on 20 random topologies;
gap to the fluid bound without fading 2.6 = 2.5 (model) + 0.1 (imitation) + 0.0 (observation) pp;
model term under Rayleigh fading 14.5 pp.
Output: figures/graphical_abstract.pdf (+ .png preview), 13 cm wide.
"""
import os
import sys

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

sys.path.insert(0, os.path.dirname(__file__))
import paper4_style as st  # noqa: E402

st.apply()
C = st.OKABE_ITO
OUT = sys.argv[1] if len(sys.argv) > 1 else "figures/graphical_abstract"

fig = plt.figure(figsize=(13 / 2.54, 6.2 / 2.54))
plt.rcParams.update({"xtick.labelsize": 7, "ytick.labelsize": 7, "axes.labelsize": 7.5})
fig.text(0.5, 0.95, "Learned multi-AP coordination is limited by the teacher's model, not by decentralization",
         ha="center", va="top", fontsize=8.5, fontweight="bold")

# Panel A: method flow
axf = fig.add_axes([0.01, 0.06, 0.36, 0.78])
axf.set_xlim(0, 1)
axf.set_ylim(0, 1)
axf.axis("off")
boxes = [
    (0.86, "Periodic LP time-sharing teacher", "central, link table and mean loads", C["blue"]),
    (0.50, "Imitation on visited states", "behavior cloning + DAgger relabelling", C["orange"]),
    (0.14, "Decentralized MAPPO actors", "own queues + shared slot-clock phase", C["green"]),
]
for y, title, sub, col in boxes:
    axf.add_patch(FancyBboxPatch((0.04, y - 0.12), 0.92, 0.24, boxstyle="round,pad=0.01,rounding_size=0.03",
                                 facecolor="white", edgecolor=col, linewidth=1.2))
    axf.text(0.5, y + 0.035, title, ha="center", va="center", fontsize=7.5, fontweight="bold")
    axf.text(0.5, y - 0.055, sub, ha="center", va="center", fontsize=6.5, color=st.GRAY)
for y0, y1 in [(0.74, 0.62), (0.38, 0.26)]:
    axf.add_patch(FancyArrowPatch((0.5, y0), (0.5, y1), arrowstyle="-|>", mutation_scale=12,
                                  color="#222222", linewidth=1.0))

# Panel B: retention
axb = fig.add_axes([0.45, 0.17, 0.2, 0.62])
names = ["Imitation\nonly", "RL\nonly"]
vals = [99.9, 76.1]
bars = axb.bar(names, vals, width=0.55, color=[C["green"], C["vermillion"]], edgecolor="white", linewidth=1.5)
for b, v in zip(bars, vals):
    axb.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.5)
axb.set_ylim(0, 112)
axb.set_yticks([0, 25, 50, 75, 100])
axb.set_ylabel("Teacher throughput retained (%)")
axb.set_title("Decentralized MAPPO, 20 topologies", fontsize=7.5)
st.grid(axb)

# Panel C: gap decomposition
axc = fig.add_axes([0.745, 0.17, 0.235, 0.62])
xs = [0, 1]
axc.bar(xs, [2.6, 14.5], width=0.55, color=C["blue"], edgecolor="white", linewidth=1.5)
axc.text(0, 2.6 + 0.6, "2.6 = 2.5 model\n+ 0.1 imitation\n+ 0.0 observation", ha="center", va="bottom",
         fontsize=6.2, linespacing=1.1)
axc.text(1, 14.5 + 0.6, "model term 14.5", ha="center", va="bottom", fontsize=6.2)
axc.set_xticks(xs)
axc.set_xticklabels(["No fading", "Rayleigh\nfading"])
axc.set_xlim(-0.55, 1.55)
axc.set_ylim(0, 18)
axc.set_ylabel("Percentage points of the fluid bound")
axc.set_title("Where the gap comes from", fontsize=7.5)
st.grid(axc)

os.makedirs(os.path.dirname(OUT) or ".", exist_ok=True)
fig.savefig(OUT + ".pdf")
fig.savefig(OUT + ".png", dpi=300)
print(OUT, fig.get_size_inches())
