"""Paper figure for R2 (Rayleigh, lambda=5, L01/L08/L14/L17, 3 seeds).

Paired gap (learner - LP with the same link adaptation), in percentage points of the
exact oracle, mean and 95% t-interval over the 12 (topology, seed) pairs.
Sized for one IEEE column (3.5 in) with 10 pt text so the printed text matches the body.

usage: python experiments/plot_r2_paper_gap.py <repo root> <out dir>
"""
import csv, glob, json, os, sys
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

ROOT, OUT = sys.argv[1], sys.argv[2]
R = os.path.join(ROOT, "experiments")

learn = defaultdict(dict)
for path in glob.glob(os.path.join(R, "oracle_gap_results_random_r2_rayleigh", "jobs", "*.json")):
    for r in json.load(open(path))["rows"]:
        learn[(r["topology"], r["seed"])][r["policy"]] = r["throughput"]
lp = defaultdict(dict)
for r in csv.DictReader(open(os.path.join(R, "lp_robust_results", "lp_robust.csv"))):
    if r["axis"] == "fading" and r["cond"] == "rayleigh" and float(r["load"]) == 5.0:
        k = (r["topology"], int(r["seed"]))
        lp[k][r["policy"]] = float(r["throughput"])
        lp[k]["exact_oracle"] = float(r["exact_oracle"])
keys = sorted(k for k in learn if "exact_oracle" in learn[k] and k in lp)

# (label, learner policy, matched LP policy, link adaptation, action rule)
ROWS = [
    ("MAPPO, ARF", "mappo+arf", "lp_arf", "ARF"),
    ("Central PPO, ARF", "central+arf", "lp_arf", "ARF"),
    ("MAPPO, genie", "mappo+genie", "lp_csi0", "genie"),
]


def gap(policy, ref):
    d = np.array([100 * learn[k][policy] / learn[k]["exact_oracle"]
                  - 100 * lp[k][ref] / lp[k]["exact_oracle"] for k in keys if policy in learn[k]])
    m = d.mean()
    h = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
    return m, h, len(d)


plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
    "font.size": 10, "axes.labelsize": 10, "xtick.labelsize": 10, "ytick.labelsize": 10,
    "legend.fontsize": 10, "axes.linewidth": 0.6, "pdf.fonttype": 42, "ps.fonttype": 42,
})
# action rule: color + marker so the two stay distinct in grayscale print
STYLE = {"sampled": dict(color="#1f4e9c", marker="o", mfc="#1f4e9c"),
         "argmax": dict(color="#c4570a", marker="s", mfc="white")}

fig, ax = plt.subplots(figsize=(3.5, 2.6))
ytick, ylab = [], []
for i, (label, pol, ref, _) in enumerate(ROWS):
    y = len(ROWS) - 1 - i
    for j, rule in enumerate(["sampled", "argmax"]):
        m, h, n = gap(f"{pol}/{rule}", ref)
        yy = y + (0.15 if rule == "sampled" else -0.15)
        st = STYLE[rule]
        ax.errorbar(m, yy, xerr=h, fmt=st["marker"], color=st["color"], mfc=st["mfc"],
                    ms=5, capsize=2.5, lw=1.0, label=rule if i == 0 else None)
    ytick.append(y)
    ylab.append(label)
ax.axvline(0, color="0.3", lw=0.8)
ax.axvline(-5, color="0.3", lw=0.8, ls="--")
ax.text(-5.3, -0.45, r"$-\delta$", ha="right", va="center")
ax.set_yticks(ytick, ylab)
ax.set_ylim(-0.6, len(ROWS) - 0.3)
ax.set_xlabel("Gap to LP with same MCS rule (pp)")
ax.grid(axis="x", color="0.85", lw=0.5)
ax.set_axisbelow(True)
ax.set_xlim(-25, 2)
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False, handletextpad=0.3, columnspacing=1.2, borderaxespad=0.1)
fig.tight_layout(pad=0.2)
os.makedirs(OUT, exist_ok=True)
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(OUT, f"r2_paper_gap.{ext}"), dpi=300)
print(f"pairs: {len(keys)}")
for label, pol, ref, _ in ROWS:
    for rule in ("sampled", "argmax"):
        m, h, n = gap(f"{pol}/{rule}", ref)
        print(f"{label:18s} {rule:8s} vs {ref:8s}: {m:+.1f} pp, 95% CI [{m-h:+.1f}, {m+h:+.1f}], n={n}")
