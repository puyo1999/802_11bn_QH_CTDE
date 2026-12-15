"""Paper 4 figure: retention kappa and fidelity F per random topology (E2, lambda = 5, scenario S1).

usage: python experiments/plot_e2_kappa_fidelity.py [outdir]
Writes e2_kappa_fidelity.pdf/.png and e2_kappa_fidelity_caption.txt.

Layout (one IEEE column, 3.5 in wide, 10 pt text at print size):
  (a) retention kappa per topology: one marker per policy at the mean over the two training seeds, a thin
      vertical segment spanning the two seeds, and a step line for the non-inferiority threshold of H3
      (kappa >= 1 - 0.05 U / T_LP on each topology);
  (b) imitation fidelity F per topology, same encoding;
  (c) coordination headroom H = 1 - T_CoTDMA / T_oracle of the topology (bars);
  right column: mean over the 20 topologies with the bootstrap 95% confidence interval (10,000 resamples).
Topologies are sorted by H. Color, marker shape and fill encode the policy, so the figure reads in grayscale.
Style: experiments/paper4_style.py (Times, Okabe-Ito colors, left/bottom spines only, vector PDF).
"""
import glob
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpec

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paper4_style as st

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "experiments")
DIRS = {"e4_il_only": "", "e2c_random_lp": "ilppo:", "e2c_random_rl_mappo": "rl:"}
TEACHER = "lp_clock20"
DELTA = 0.05
U = json.load(open("experiments/e0_upper_bound.json"))

rows = defaultdict(dict)
for d, prefix in DIRS.items():
    for path in glob.glob(f"experiments/oracle_gap_results_{d}/jobs/*.json"):
        for r in json.load(open(path))["rows"]:
            pol = r["policy"]
            if "/" in pol:
                pol = prefix + pol
            rows[(r["topology"], r["seed"])][pol] = (r["throughput"], r.get("fidelity"))
topos = sorted({t for t, _ in rows})
# The LP teacher under the students' genie link adaptation (teacher_genie_s1.py); the stored lp_clock20 used the
# MCS of the plan.
_tg = json.load(open("experiments/teacher_genie_s1.json"))
for (t, s), d in rows.items():
    if TEACHER in d:
        assert d[TEACHER][0] == _tg[t][str(s)]["plan_mcs"], (t, s)
        d[TEACHER] = (_tg[t][str(s)]["genie"], None)


def seeds(pol, t, idx):
    """Per-seed kappa (idx 0) or F (idx 1) in percent on topology t."""
    out = []
    for (tt, _), d in sorted(rows.items()):
        if tt == t and pol in d and TEACHER in d:
            out.append(100 * (d[pol][0] / d[TEACHER][0] if idx == 0 else d[pol][1]))
    return np.array(out)


def headroom(t):
    v = [1 - d["co_tdma"][0] / d["exact_oracle"][0] for (tt, _), d in rows.items()
         if tt == t and "co_tdma" in d and "exact_oracle" in d]
    return 100 * np.mean(v)


def kappa_threshold(t):
    """Smallest kappa that meets T_S - T_LP >= -delta U on topology t (mean over seeds)."""
    v = [1 - DELTA * U[t]["U_ep"] / d[TEACHER][0] for (tt, _), d in rows.items() if tt == t and TEACHER in d]
    return 100 * np.mean(v)


def boot_ci(x, n=10_000, seed=0):
    rng = np.random.default_rng(seed)
    m = rng.choice(x, size=(n, len(x)), replace=True).mean(1)
    return np.percentile(m, [2.5, 97.5])


# (policy key, legend label, face color, edge color, marker, x offset)
SERIES = [
    ("mappo+genie/argmax", "Imitation only (distilled)", st.OKABE_ITO["blue"], "#003b5c", "o", -0.24),
    ("ilppo:mappo+genie/argmax", "Imitation + RL (ablation)", st.OKABE_ITO["vermillion"], "#6e2c00", "^", 0.0),
    ("rl:mappo+genie/argmax", "RL only (same observation)", "white", st.GRAY, "s", 0.24),
]
H = np.array([headroom(t) for t in topos])
order = np.argsort(H)
x = np.arange(len(topos))

st.apply()
fig = plt.figure(figsize=(3.5, 6.0))
gs = GridSpec(3, 2, figure=fig, width_ratios=[5.2, 1.0], height_ratios=[1.25, 1.0, 0.55],
              hspace=0.2, wspace=0.06, left=0.15, right=0.98, top=0.815, bottom=0.10)
ax_k, ax_f, ax_h = (fig.add_subplot(gs[i, 0]) for i in range(3))
sx_k, sx_f = fig.add_subplot(gs[0, 1], sharey=ax_k), fig.add_subplot(gs[1, 1], sharey=ax_f)
for a in (ax_f, ax_h):
    a.sharex(ax_k)

for ax, sx, idx in ((ax_k, sx_k, 0), (ax_f, sx_f, 1)):
    for j, (key, lab, face, edge, mk, dx) in enumerate(SERIES):
        per = [seeds(key, topos[i], idx) for i in order]
        mean = np.array([p.mean() for p in per])
        for xi, p in zip(x, per):
            ax.plot([xi + dx] * 2, [p.min(), p.max()], color=edge, linewidth=0.7, alpha=0.8, zorder=2)
        ax.plot(x + dx, mean, linestyle="none", marker=mk, markersize=4.2, markeredgewidth=0.8,
                markerfacecolor=face, markeredgecolor=edge, zorder=3, label=lab)
        lo, hi = boot_ci(mean)
        sx.errorbar([j], [mean.mean()], yerr=[[mean.mean() - lo], [hi - mean.mean()]], fmt=mk, markersize=4.5,
                    markerfacecolor=face, markeredgecolor=edge, ecolor=edge, elinewidth=0.9, capsize=2.0,
                    markeredgewidth=0.8)
    sx.set_xlim(-0.6, len(SERIES) - 0.4)
    sx.set_xticks([])
    sx.tick_params(labelleft=False)
    sx.spines["bottom"].set_visible(False)
    for a in (ax, sx):
        st.grid(a)
        a.yaxis.set_minor_locator(matplotlib.ticker.AutoMinorLocator(2))

# Teacher reference and non-inferiority threshold of H3.
for a in (ax_k, sx_k):
    a.axhline(100, color="#191919", linewidth=0.8, linestyle="--", zorder=1)
thr = np.array([kappa_threshold(topos[i]) for i in order])
ax_k.step(np.r_[x - 0.5, x[-1] + 0.5], np.r_[thr, thr[-1]], where="post", color="#666666", linewidth=0.7,
          linestyle=(0, (1, 1.2)), zorder=1)
ax_k.set_ylim(45, 106)
ax_k.set_ylabel(r"Retention $\kappa$ (%)")
ax_f.set_ylim(0, 105)
ax_f.set_ylabel(r"Fidelity $F$ (%)")
sx_k.set_title("Mean", fontsize=8.5, pad=2)

# Headroom bars.
ax_h.bar(x, H[order], width=0.62, color="#c8c8c8", edgecolor=st.GRAY, linewidth=0.5)
ax_h.set_ylim(0, 75)
ax_h.set_yticks([0, 25, 50, 75])
ax_h.set_ylabel(r"$H$ (%)")
st.grid(ax_h)
ax_h.set_xticks(x)
ax_h.set_xticklabels([topos[i] for i in order], rotation=90, fontsize=8)
ax_h.set_xlim(-0.6, len(x) - 0.4)
ax_h.set_xlabel(r"Topology (sorted by headroom $H$)")
for a in (ax_k, ax_f):
    a.tick_params(labelbottom=False)
for a, tag in ((ax_k, "(a) Retention of the LP teacher"), (ax_f, "(b) Agreement with the teacher's decisions"),
               (ax_h, "(c) Coordination headroom of the topology")):
    a.set_title(tag, loc="left", fontsize=8.5, pad=2)

handles, labels = ax_k.get_legend_handles_labels()
handles += [plt.Line2D([], [], color="#191919", linewidth=0.8, linestyle="--"),
            plt.Line2D([], [], color="#666666", linewidth=0.7, linestyle=(0, (1, 1.2)))]
labels += [r"LP teacher ($\kappa$ = 100%)", r"H3 margin ($\delta$ = 5% of $U$)"]
fig.legend(handles, labels, loc="upper left", ncol=1, frameon=False, bbox_to_anchor=(0.11, 1.0),
           handletextpad=0.4, handlelength=1.6, labelspacing=0.15, title="MAPPO students (one actor per AP)",
           title_fontsize=8.5, alignment="left")
for ext in ("pdf", "png"):
    fig.savefig(OUT / f"e2_kappa_fidelity.{ext}", dpi=300)

caption = (
    "Retention kappa = T/T_LP (a), imitation fidelity F (b), and coordination headroom H (c) on the 20 random "
    "topologies (lambda = 5, scenario S1, deterministic execution), sorted by H. Markers give the mean over two "
    "training seeds and vertical segments span the two seeds; the right column gives the mean over the 20 "
    "topologies with the bootstrap 95% confidence interval. The dashed line marks the periodic LP teacher "
    "(P = 20); the dotted step line marks, on each topology, the smallest kappa that satisfies the "
    "non-inferiority margin of H3 (delta = 5% of U). Circles: MAPPO distilled by imitation of the LP teacher on "
    "its own states; triangles: the same student with the PPO term added (ablation of the RL term); open "
    "squares: MAPPO trained by RL alone with the same observation, including the slot phase.")
(OUT / "e2_kappa_fidelity_caption.txt").write_text(caption + "\n")
print("saved", OUT / "e2_kappa_fidelity.pdf")
print("H3 threshold range", thr.min().round(2), thr.max().round(2))
