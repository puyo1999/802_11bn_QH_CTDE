"""Paper 4 figure: fixed topologies T1, T5, T6 and random topology L01 (one IEEE column, 10 pt text).

usage: python experiments/plot_topologies.py [outdir]
Writes topologies.pdf/.png and topologies_caption.txt. AP: filled triangle; STA: filled circle; STA in an
overlap region: open square; thin line: association of a STA with its serving AP.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import yaml

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "experiments")
fixed = yaml.safe_load(open("configs/topologies.yaml"))["topologies"]
rand = {v["name"]: v for v in yaml.safe_load(open("configs/topologies_random.yaml"))["topologies"].values()}
panels = [("T1", fixed["T1"]), ("T5", fixed["T5"]), ("T6", fixed["T6"]), ("L01", rand["L01"])]

plt.rcParams.update({"font.family": "serif", "font.size": 10, "axes.linewidth": 0.6,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6})
fig, axes = plt.subplots(2, 2, figsize=(3.5, 3.7))
for ax, (name, topo) in zip(axes.flat, panels):
    aps = topo["ap_positions"]
    for sta in topo["stas"]:
        (x, y), (ax_, ay) = sta["position"], aps[sta["ap"]]
        ax.plot([x, ax_], [y, ay], color="#9a9a9a", linewidth=0.6, zorder=1)
        ov = "overlap_with" in sta
        ax.plot(x, y, marker="s" if ov else "o", markersize=4.5, color="#1f5fbf",
                markerfacecolor="white" if ov else "#1f5fbf", markeredgewidth=1.0, linestyle="none", zorder=2)
    for i, (x, y) in enumerate(aps):
        ax.plot(x, y, marker="^", markersize=7, color="black", linestyle="none", zorder=3)
    ax.set_title(name, fontsize=10, pad=2)
    ax.set_aspect("equal", adjustable="datalim")
    ax.margins(0.12)
    ax.tick_params(labelsize=8, length=2)
for ax in axes[1]:
    ax.set_xlabel("x (m)", fontsize=9)
for ax in axes[:, 0]:
    ax.set_ylabel("y (m)", fontsize=9)
h = [plt.Line2D([], [], marker="^", color="black", linestyle="none", markersize=7, label="AP"),
     plt.Line2D([], [], marker="o", color="#1f5fbf", linestyle="none", markersize=4.5, label="STA"),
     plt.Line2D([], [], marker="s", color="#1f5fbf", markerfacecolor="white", linestyle="none", markersize=4.5,
                label="STA in overlap region")]
fig.legend(handles=h, loc="upper center", ncol=3, frameon=False, fontsize=9, handletextpad=0.2, columnspacing=0.8)
fig.tight_layout(rect=(0, 0, 1, 0.93), h_pad=0.5, w_pad=0.5)
for ext in ("pdf", "png"):
    fig.savefig(OUT / f"topologies.{ext}", dpi=300)
(OUT / "topologies_caption.txt").write_text(
    "Fixed topologies T1, T5, and T6 and the random topology L01. Filled triangles: APs; filled circles: STAs; "
    "open squares: STAs in an overlap region; thin lines: association of every STA with its serving AP.\n")
print("saved", OUT / "topologies.pdf")
