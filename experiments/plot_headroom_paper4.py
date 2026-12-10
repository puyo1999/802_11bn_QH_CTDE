"""Paper 4 figure: coordination headroom of the 200 random topologies R000-R199 (double column, 10 pt text).

usage: python experiments/plot_headroom_paper4.py [outdir]   -> fig_random_headroom.pdf/.png + caption txt

(a) measured headroom H = 1 - T_CoTDMA / T_oracle (mean over three seeds) versus the offered load relative to the
    capacity of Co-TDMA, nu = lambda |K| / 23, one marker per topology and arrival rate (lambda = 1, 5, 8);
    the line and band give the median and interquartile range in logarithmic bins of nu; open circles mark the
    fixed topologies T1 and T3-T6.
(b) measured H versus the parameter-free prediction of the time-sharing LP, H_hat = 1 - Theta_1 / Theta
    (experiments/headroom_model.py), with the identity line and R^2 and mean absolute error per arrival rate.
(c) H by the number of APs at lambda = 5 and 8: boxes (interquartile range, median, whiskers 1.5 IQR) with every
    topology as a jittered point and the number of topologies under each pair of boxes.
Style: experiments/paper4_style.py (Times, Okabe-Ito colors in fixed order for N = 3..6, each with its own marker).
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "paper", "figures"))
from argparse import Namespace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

import make_figures as mf
import paper4_style as st
from src.envs.topology_registry import get_registry

OUT = sys.argv[1] if len(sys.argv) > 1 else "experiments"
CACHE = os.path.join(HERE, "headroom_model_records.json")
STYLE_N = st.N_STYLE
EDGE_N = {3: "#003b5c", 4: "#7a5300", 5: "#00513b", 6: "#7a3f63"}


def model_records():
    """(lambda, topology, N, nu, H, H_hat) for R000-R199; cached because the LP takes a few minutes."""
    if os.path.exists(CACHE):
        return json.load(open(CACHE))
    import headroom_model as hm
    from oracle_gap import make_oracle_env
    measured = hm.per_topology(hm.load_rows("stage1"))
    registry = get_registry(hm.TOPOLOGY_FILE)
    args = Namespace(config="configs/qh_ctde.yaml", episode_len=200, fading="none", fading_rho=0.0)
    loads = sorted({k[0] for k in measured})
    recs = []
    for t in sorted({k[1] for k in measured}):
        env = make_oracle_env(args, registry.get(t), loads[0])
        harsh = (1.0 - env.harsh_start_step / env.max_episodes) if env.harsh_mode_enabled else 0.0
        regimes = [(1.0 - harsh, *hm.service_vectors(env, False))]
        if harsh > 0:
            regimes.append((harsh, *hm.service_vectors(env, True)))
        n_sta = regimes[0][1].shape[1]
        for lam in loads:
            if (lam, t) not in measured:
                continue
            lp = 1 - sum(w * hm.lp_throughput(r[s], lam) for w, r, s in regimes) / \
                sum(w * hm.lp_throughput(r, lam) for w, r, s in regimes)
            recs.append(dict(lam=lam, topo=t, n_aps=len(env.topo.sta_positions), nu=lam * n_sta / mf.CO_TDMA_CAPACITY,
                             H=1 - measured[(lam, t)]["co_tdma"], H_hat=lp))
    json.dump(recs, open(CACHE, "w"))
    return recs


recs = model_records()
st.apply()
fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.85), gridspec_kw={"width_ratios": [1.45, 1.0, 1.05]})

# (a) H versus nu.
ax = axes[0]
nu = np.array([r["nu"] for r in recs])
H = 100 * np.array([r["H"] for r in recs])
XMIN = 0.03
ax.axvspan(XMIN, 1.0, color="#f3f3f3", zorder=0)
edges = np.logspace(np.log10(nu.min() * 0.999), np.log10(nu.max() * 1.001), 14)
mid, q1, q2, q3 = [], [], [], []
for lo, hi in zip(edges[:-1], edges[1:]):
    sel = (nu >= lo) & (nu < hi)
    if sel.sum() >= 5:
        mid.append(np.sqrt(lo * hi))
        a, b, c = np.percentile(H[sel], [25, 50, 75])
        q1.append(a); q2.append(b); q3.append(c)
ax.fill_between(mid, q1, q3, color="#9c9c9c", alpha=0.28, linewidth=0, zorder=1, label="Binned IQR")
ax.plot(mid, q2, color="#191919", linewidth=1.0, zorder=4, label="Binned median")
for n, (col, mk) in STYLE_N.items():
    sel = np.array([r["n_aps"] == n for r in recs])
    ax.scatter(nu[sel], H[sel], s=11, marker=mk, facecolor=col, edgecolor=EDGE_N[n], linewidths=0.3, alpha=0.8,
               zorder=2, label=f"$N$ = {n}")
fixed = mf.ratio_by_load(mf.load(mf.HEADROOM), "co_tdma", "exact_oracle")
reg = get_registry()
fx, fy = [], []
for topo in mf.TOPO_STYLE:
    n_sta = sum(len(s) for s in reg.get(topo).sta_positions)
    loads, mean, _ = fixed[topo]
    fx += [lam * n_sta / mf.CO_TDMA_CAPACITY for lam in loads]
    fy += [100 * (1 - m) for m in mean]
ax.scatter(fx, fy, s=20, facecolors="white", edgecolors="#191919", linewidths=0.8, zorder=5,
           label="T1, T3–T6")
ax.axvline(1.0, color="#333333", linewidth=0.7, linestyle=":", zorder=3)
lo_max = H[nu <= 1].max()
hi_share = 100 * np.mean(H[nu > 1] > 10)
ax.text(0.95, 9, rf"$\nu \leq 1$: $H \leq {lo_max:.1f}\%$", ha="right", va="bottom", fontsize=8)
ax.text(0.95, 22, rf"$\nu > 1$: $H > 10\%$" + "\n" + rf"in {hi_share:.0f}% of pairs $\rightarrow$", ha="right", va="bottom", fontsize=8)
ax.set_xscale("log")
ax.set_xlim(XMIN, nu.max() * 1.3)
ax.set_xticks([0.05, 0.1, 0.2, 0.5, 1, 2, 5], ["0.05", "0.1", "0.2", "0.5", "1", "2", "5"], fontsize=9)
ax.set_ylim(-3, 85)
ax.set_xlabel(r"Offered load / Co-TDMA capacity $\nu$")
ax.set_ylabel("Headroom $H$ (%)")
ax.set_title("(a)", loc="left", fontsize=10, pad=3)
ax.legend(frameon=False, loc="upper left", handletextpad=0.2, labelspacing=0.15,
          borderaxespad=0.3, markerscale=1.2, fontsize=7.5)

# (b) measured H versus LP prediction.
ax = axes[1]
Hh = 100 * np.array([r["H_hat"] for r in recs])
lam = np.array([r["lam"] for r in recs])
ax.plot([-3, 85], [-3, 85], color="#666666", linewidth=0.7, linestyle="--", zorder=1)
lam_style = {1.0: ("#8c8c8c", "o", "white"), 5.0: (st.OKABE_ITO["blue"], "o", None), 8.0: (st.OKABE_ITO["vermillion"], "s", None)}
lines = []
for l, (col, mk, face) in lam_style.items():
    sel = lam == l
    ax.scatter(Hh[sel], H[sel], s=9, marker=mk, facecolor=face or col, edgecolor=col if face else "none",
               linewidths=0.5, alpha=0.8, zorder=2, label=rf"$\lambda$ = {l:g}")
    y, yh = H[sel], Hh[sel]
    r2 = 1 - np.sum((y - yh) ** 2) / np.sum((y - y.mean()) ** 2)
    lines.append(rf"$\lambda$ = {l:g}: MAE {np.abs(y - yh).mean():.1f}" + (rf", $R^2$ {r2:.2f}" if l > 1 else ""))
mae_all = np.abs(H - Hh).mean()
ax.text(0.97, 0.03, "\n".join(lines + [f"all: MAE {mae_all:.1f}"]) + "\n(MAE in % points)", transform=ax.transAxes,
        ha="right", va="bottom", fontsize=7.2)
ax.set_xlim(-3, 85)
ax.set_ylim(-3, 85)
ax.set_xticks([0, 20, 40, 60, 80])
ax.set_xlabel(r"LP prediction $\hat{H}$ (%)")
ax.set_ylabel("Measured $H$ (%)")
ax.set_title("(b)", loc="left", fontsize=10, pad=3)
ax.legend(frameon=False, loc="upper left", handletextpad=0.1, labelspacing=0.15, borderaxespad=0.2,
          markerscale=1.4, fontsize=7.5)

# (c) H by number of APs.
ax = axes[2]
rng = np.random.default_rng(1)
for k, (l, face, hatch) in enumerate(((5.0, "#d6ebf8", ""), (8.0, "#f7dcc8", "////"))):
    groups = [100 * np.array([r["H"] for r in recs if r["lam"] == l and r["n_aps"] == n]) for n in STYLE_N]
    pos = np.arange(len(STYLE_N)) + (k - 0.5) * 0.38
    box = ax.boxplot(groups, positions=pos, widths=0.32, patch_artist=True, showfliers=False,
                     medianprops={"color": "#191919", "linewidth": 1.1},
                     whiskerprops={"linewidth": 0.6}, capprops={"linewidth": 0.6})
    for patch in box["boxes"]:
        patch.set(facecolor=face, edgecolor="#444444", linewidth=0.6, hatch=hatch)
    for p, g, (n, (col, mk)) in zip(pos, groups, STYLE_N.items()):
        ax.scatter(p + rng.uniform(-0.09, 0.09, len(g)), g, s=4, marker=mk, color=col, edgecolor=EDGE_N[n],
                   linewidths=0.2, alpha=0.75, zorder=3)
    ax.bar([0], [0], color=face, edgecolor="#444444", linewidth=0.6, hatch=hatch, label=rf"$\lambda$ = {l:g}")
for i, n in enumerate(STYLE_N):
    cnt = sum(1 for r in recs if r["lam"] == 5.0 and r["n_aps"] == n)
    ax.text(i, -1.5, f"n={cnt}", ha="center", va="top", fontsize=7, color="#444444")
ax.set_xticks(range(len(STYLE_N)), [str(n) for n in STYLE_N])
ax.set_ylim(-9, 85)
ax.set_xlabel("Number of APs $N$")
ax.set_ylabel("Headroom $H$ (%)")
ax.set_title("(c)", loc="left", fontsize=10, pad=3)
ax.legend(frameon=False, loc="upper left", fontsize=7.5, handlelength=1.4, borderaxespad=0.2)

for a in axes:
    st.grid(a)
    a.yaxis.set_minor_locator(matplotlib.ticker.AutoMinorLocator(2))
axes[0].xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
fig.tight_layout(w_pad=0.8)
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(OUT, f"fig_random_headroom.{ext}"), dpi=300)
open(os.path.join(OUT, "fig_random_headroom_caption.txt"), "w").write(
    "Coordination headroom H of the 200 random topologies R000-R199 (mean over three seeds). (a) H versus the "
    "offered load relative to the capacity of Co-TDMA, one marker per topology and arrival rate; line and band: "
    "median and interquartile range in logarithmic bins of nu; open circles: fixed topologies T1 and T3-T6; "
    "shaded region and dotted line: nu <= 1. (b) Measured H versus the time-sharing LP prediction H_hat; dashed "
    "line: identity. (c) H by the number of APs N at lambda = 5 (plain) and lambda = 8 (hatched); boxes span the "
    "interquartile range, whiskers extend to 1.5 times the interquartile range, and dots are single topologies.\n")
print("saved", OUT, "| nu<=1 max", round(lo_max, 2), "| nu>1 share", round(hi_share, 1), "| MAE all", round(mae_all, 2))
