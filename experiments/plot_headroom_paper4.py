"""Paper 4 figure: coordination headroom of R000-R199 (from the Paper 1 analysis), redrawn with the Paper 4 notation
(nu = offered load / Co-TDMA capacity; rho is T/U in Paper 4), 10 pt text, color and marker per number of APs.

usage: python experiments/plot_headroom_paper4.py [outdir]   -> fig_random_headroom.pdf/.png
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "paper", "figures"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml
import make_figures as mf
from src.envs.topology_registry import get_registry

OUT = sys.argv[1] if len(sys.argv) > 1 else "experiments"
plt.rcParams.update({"font.family": "serif", "font.size": 10, "axes.linewidth": 0.6})
design = {t: s["design"] for t, s in yaml.safe_load(open(mf.RANDOM_TOPOS))["topologies"].items()}
data = mf.ratio_by_load(mf.load(mf.RANDOM_STAGE1), "co_tdma", "exact_oracle")
style_n = {3: ("#2a78d6", "o"), 4: ("#eb6834", "s"), 5: ("#1baf7a", "^"), 6: ("#8a5cc2", "D")}
fig, axes = plt.subplots(1, 2, figsize=(7.16, 3.0), gridspec_kw={"width_ratios": [1.6, 1]})
ax = axes[0]
for n, (color, mk) in style_n.items():
    xs, ys = [], []
    for topo, (loads, mean, _) in data.items():
        if design[topo]["n_aps"] != n:
            continue
        n_sta = n * design[topo]["stas_per_ap"]
        xs += [lam * n_sta / mf.CO_TDMA_CAPACITY for lam in loads]
        ys += [100 * (1 - m) for m in mean]
    ax.scatter(xs, ys, s=12, color=color, marker=mk, alpha=0.75, linewidths=0, label=f"N = {n}")
fixed = mf.ratio_by_load(mf.load(mf.HEADROOM), "co_tdma", "exact_oracle")
reg = get_registry()
xs, ys = [], []
for topo in mf.TOPO_STYLE:
    n_sta = sum(len(s) for s in reg.get(topo).sta_positions)
    loads, mean, _ = fixed[topo]
    xs += [lam * n_sta / mf.CO_TDMA_CAPACITY for lam in loads]
    ys += [100 * (1 - m) for m in mean]
ax.scatter(xs, ys, s=22, facecolors="none", edgecolors="black", linewidths=0.8, label="Fixed topologies")
ax.axvline(1.0, color="#52514e", linewidth=0.8, linestyle=":")
ax.set_xscale("log")
ax.set_xticks([0.05, 0.1, 0.2, 0.5, 1, 2, 5], ["0.05", "0.1", "0.2", "0.5", "1", "2", "5"])
ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
ax.set_xlabel(r"Offered load / Co-TDMA capacity $\nu$")
ax.set_ylabel("Headroom $H$ (%)")
ax.set_title("(a)", loc="left", fontsize=10)
ax.legend(fontsize=9, frameon=False, loc="upper left", handletextpad=0.2, labelspacing=0.25)
ax.grid(axis="y", color="#e5e4e0", linewidth=0.6)
ax = axes[1]
for k, lam in enumerate((5.0, 8.0)):
    groups = [[100 * (1 - data[t][1][data[t][0].index(lam)]) for t in data if design[t]["n_aps"] == n] for n in style_n]
    pos = np.arange(len(style_n)) + (k - 0.5) * 0.36
    box = ax.boxplot(groups, positions=pos, widths=0.3, patch_artist=True, showfliers=False,
                     medianprops={"color": "black", "linewidth": 1})
    for patch in box["boxes"]:
        patch.set(facecolor=("#2a78d6", "#eb6834")[k], alpha=0.6, linewidth=0.6, hatch=("", "///")[k])
    ax.bar([0], [0], color=("#2a78d6", "#eb6834")[k], alpha=0.6, hatch=("", "///")[k], label=rf"$\lambda$ = {lam:g}")
ax.set_xticks(range(len(style_n)), [str(n) for n in style_n])
ax.set_xlabel("Number of APs $N$")
ax.set_title("(b)", loc="left", fontsize=10)
ax.legend(fontsize=9, frameon=False, loc="upper left")
ax.grid(axis="y", color="#e5e4e0", linewidth=0.6)
fig.tight_layout()
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(OUT, f"fig_random_headroom.{ext}"), dpi=300)
print("saved")
