"""Paper 4 figure: fixed topologies T1, T5, T6 and random topology L01 (one IEEE column, 10 pt text).

usage: python experiments/plot_topologies.py [outdir]
Writes topologies.pdf/.png and topologies_caption.txt.
Encoding: AP i = filled triangle in color i (Okabe-Ito, fixed order AP1..AP4) with label; STA = filled circle in
the color of its serving AP, joined to it by a solid line; STA in an overlap region = open square, joined by
dashed gray lines to every AP whose transmission blocks it. Style: experiments/paper4_style.py.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paper4_style as st

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "experiments")
fixed = yaml.safe_load(open("configs/topologies.yaml"))["topologies"]
rand = {v["name"]: v for v in yaml.safe_load(open("configs/topologies_random.yaml"))["topologies"].values()}
panels = [("T1", fixed["T1"]), ("T5", fixed["T5"]), ("T6", fixed["T6"]), ("L01", rand["L01"])]
AP_COLORS = [st.N_STYLE[n][0] for n in (3, 4, 5, 6)]
AP_EDGE = ["#003b5c", "#7a5300", "#00513b", "#7a3f63"]

st.apply()
fig, axes = plt.subplots(2, 2, figsize=(3.5, 4.0))
for ax, (name, topo) in zip(axes.flat, panels):
    aps = topo["ap_positions"]
    for sta in topo["stas"]:
        (x, y), a = sta["position"], sta["ap"]
        for o in sta.get("overlap_with", []):
            ox, oy = aps[o]
            ax.plot([x, ox], [y, oy], color="#8c8c8c", linewidth=0.6, linestyle=(0, (2.5, 1.5)), zorder=1)
        ax.plot([x, aps[a][0]], [y, aps[a][1]], color=AP_COLORS[a], linewidth=0.9, zorder=2)
        ov = "overlap_with" in sta
        ax.plot(x, y, marker="s" if ov else "o", markersize=4.2 if ov else 3.8, linestyle="none", zorder=3,
                markerfacecolor="white" if ov else AP_COLORS[a], markeredgecolor=AP_EDGE[a], markeredgewidth=0.9)
    xs = [p[0] for p in aps] + [s["position"][0] for s in topo["stas"]]
    ys = [p[1] for p in aps] + [s["position"][1] for s in topo["stas"]]
    span = max(max(xs) - min(xs), max(ys) - min(ys))
    cx, cy = (max(xs) + min(xs)) / 2, (max(ys) + min(ys)) / 2
    half = span / 2 + max(7.0, 0.2 * span)
    pts = [(p[0], p[1]) for p in aps] + [tuple(s_["position"]) for s_ in topo["stas"]]
    # segments from STAs to serving APs, sampled, so labels avoid the association lines
    for s_ in topo["stas"]:
        (sx, sy), (ax0, ay0) = s_["position"], aps[s_["ap"]]
        pts += [(sx + (ax0 - sx) * t / 6, sy + (ay0 - sy) * t / 6) for t in range(1, 6)]
    placed = []
    d = 0.13 * 2 * half
    for i, (x, y) in enumerate(aps):
        ax.plot(x, y, marker="^", markersize=7.5, linestyle="none", zorder=4, markerfacecolor=AP_COLORS[i],
                markeredgecolor="#111111", markeredgewidth=0.7)
        best, best_score = None, -1.0
        for ang in (90, 45, 135, 0, 180, 270, 315, 225):
            import math
            lx, ly = x + d * math.cos(math.radians(ang)), y + d * 0.8 * math.sin(math.radians(ang))
            if not (cx - half + 0.08 * half < lx < cx + half - 0.08 * half and ly < cy + half - 0.05 * half
                    and ly > cy - half + 0.05 * half):
                continue
            score = min(math.hypot(lx - px, ly - py) for px, py in pts + placed)
            if score > best_score + 1e-6:
                best, best_score = (lx, ly), score
        placed.append(best)
        ax.text(best[0], best[1], f"AP{i + 1}", ha="center", va="center", fontsize=7.5, zorder=5)
    n_sta = len(topo["stas"])
    ax.set_title(rf"{name}: $N$ = {len(aps)}, $|\mathcal{{K}}|$ = {n_sta}", fontsize=9, pad=3)
    ax.set_xlim(cx - half, cx + half)
    ax.set_ylim(cy - half, cy + half)
    ax.set_aspect("equal")
    ax.tick_params(labelsize=8)
    ax.grid(color=st.GRID, linewidth=0.45)
    ax.set_axisbelow(True)
for ax in axes[1]:
    ax.set_xlabel("$x$ (m)", fontsize=9)
for ax in axes[:, 0]:
    ax.set_ylabel("$y$ (m)", fontsize=9)
h = [plt.Line2D([], [], marker="^", markerfacecolor="white", markeredgecolor="#111111", linestyle="none",
                markersize=7, label="AP (color = AP index)"),
     plt.Line2D([], [], marker="o", color=AP_COLORS[0], markeredgecolor=AP_EDGE[0], linewidth=0.9, markersize=3.8,
                label="STA and its serving AP"),
     plt.Line2D([], [], marker="s", markerfacecolor="white", markeredgecolor=AP_EDGE[0], color="none",
                markersize=4.2, label="STA in an overlap region"),
     plt.Line2D([], [], color="#8c8c8c", linewidth=0.6, linestyle=(0, (2.5, 1.5)),
                label="Overlapping AP (blocks the STA)")]
fig.legend(handles=h, loc="upper center", ncol=2, fontsize=7.8, handletextpad=0.3, columnspacing=0.8,
           labelspacing=0.25, handlelength=1.8, bbox_to_anchor=(0.53, 1.0))
fig.tight_layout(rect=(0, 0, 1, 0.9), h_pad=0.6, w_pad=0.4)
for ext in ("pdf", "png"):
    fig.savefig(OUT / f"topologies.{ext}", dpi=300)
(OUT / "topologies_caption.txt").write_text(
    "Fixed topologies T1, T5, and T6 and the random topology L01, with the number of APs N and of STAs |K|. "
    "Triangles: APs, colored by index; filled circles: STAs in the color of the serving AP, joined to it by a solid "
    "line; open squares: STAs in an overlap region, joined by dashed lines to every AP whose transmission blocks "
    "them.\n")
print("saved", OUT / "topologies.pdf")
