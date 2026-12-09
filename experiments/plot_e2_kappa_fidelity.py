"""Paper 4 figure: retention kappa and fidelity F per random topology (E2 stage 2, lambda = 5, S1).

usage: python experiments/plot_e2_kappa_fidelity.py [outdir]
Writes e2_kappa_fidelity.pdf/.png and e2_kappa_fidelity_caption.txt.
Size: one IEEE column (3.5 in), text at 10 pt to match the body text at print size.
Color and marker both encode the policy, so the figure reads in grayscale.
"""
import glob, json, sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "experiments")
DIRS = {"e4_il_only": "", "e2c_random_lp": "ilppo:", "e2c_random_rl_mappo": "rl:"}
TEACHER = "lp_clock20"
rows = defaultdict(dict)
for d, prefix in DIRS.items():
    for path in glob.glob(f"experiments/oracle_gap_results_{d}/jobs/*.json"):
        for r in json.load(open(path))["rows"]:
            pol = r["policy"]
            if "/" in pol:
                pol = prefix + pol
            rows[(r["topology"], r["seed"])][pol] = (r["throughput"], r.get("fidelity"))
topos = sorted({t for t, _ in rows})


def per_topo(pol, idx):
    out = []
    for t in topos:
        v = [(d[pol][0] / d[TEACHER][0]) if idx == 0 else d[pol][1]
             for (tt, _), d in rows.items() if tt == t and pol in d and TEACHER in d]
        out.append(100 * np.mean(v))
    return np.array(out)


# (policy key, legend label, color, marker, filled)
SERIES = [
    ("mappo+genie/argmax", "MARL (CTDE), distilled (imitation)", "#1f5fbf", "o", True),
    ("ilppo:mappo+genie/argmax", "MARL (CTDE), imitation + RL", "#c0392b", "^", True),
    ("rl:mappo+genie/argmax", "MARL (CTDE), RL only", "#6b6b6b", "s", False),
]
order = np.argsort(per_topo(SERIES[0][0], 0))
x = np.arange(len(topos))

plt.rcParams.update({"font.family": "serif", "font.size": 10, "axes.linewidth": 0.6,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6})
fig, axes = plt.subplots(2, 1, figsize=(3.5, 4.6), sharex=True)
for ax, idx, ylabel in ((axes[0], 0, r"Retention $\kappa$ (%)"), (axes[1], 1, r"Fidelity $F$ (%)")):
    for key, lab, col, mk, filled in SERIES:
        y = per_topo(key, idx)[order]
        ax.plot(x, y, linestyle="none", marker=mk, markersize=5, markeredgewidth=1.0, color=col,
                markerfacecolor=col if filled else "white", label=lab)
    if idx == 0:
        ax.axhline(100, color="black", linewidth=0.8, linestyle="--")
        ax.text(-0.4, 101, "LP teacher", ha="left", va="bottom")
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", linewidth=0.4, color="#d0d0d0")
    ax.set_axisbelow(True)
axes[0].set_ylim(50, 110)
axes[1].set_ylim(0, 105)
axes[1].set_xticks(x)
axes[1].set_xticklabels([topos[i] for i in order], rotation=90)
axes[1].set_xlabel(r"Topology (sorted by distilled MARL $\kappa$)")
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", ncol=1, frameon=False, bbox_to_anchor=(0.55, 1.0),
           handletextpad=0.3, borderaxespad=0.1, labelspacing=0.25)
fig.tight_layout(rect=(0, 0, 1, 0.86), h_pad=0.4)
for ext in ("pdf", "png"):
    fig.savefig(OUT / f"e2_kappa_fidelity.{ext}", dpi=300)
caption = ("Retention kappa = T/T_LP (top) and imitation fidelity F (bottom) of the students on the 20 random "
           "topologies (lambda = 5, scenario S1, deterministic execution, mean over two training seeds). The dashed "
           "line marks the periodic LP teacher (P = 20). Filled circles, MARL (CTDE), distilled (imitation): MARL student with one actor per AP, "
           "trained by imitation of the LP teacher on the states it visits; filled triangles, MARL (CTDE), imitation + RL: "
           "the same student trained with the imitation term and the PPO term, the imitation weight decaying to zero at "
           "half of training (ablation of the RL term); open squares, MARL (CTDE), RL only: the same MARL learner trained by RL alone with the same observation, including the slot phase.")
(OUT / "e2_kappa_fidelity_caption.txt").write_text(caption + "\n")
print("saved", OUT / "e2_kappa_fidelity.pdf")
