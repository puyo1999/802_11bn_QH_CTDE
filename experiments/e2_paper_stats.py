"""Paper 4 E2 stage 2 statistics in the form fixed in Section VI (Statistical tests).

usage: python experiments/e2_paper_stats.py [out.txt]

Unit = topology (seeds averaged first), n = 20 random topologies L00-L19, lambda = 5.
Throughputs are expressed in % of the exact per-slot oracle of the same episode, so differences are
"pp of exact oracle". U (eq. U) is not computed yet (E0); the H3 margin uses delta * T_exact as a
stand-in and is labelled as such.
For every comparison: mean difference, bootstrap 95% CI (10,000 resamples, seed 0),
pairs ahead, two-sided Wilcoxon p (H1, H2) or one-sided (H3), Holm-corrected p within the family,
and rank-biserial correlation r = (W+ - W-) / (W+ + W-).
Also: retention kappa = T/T_LP and fidelity F per student (mean and bootstrap CI).
"""
import glob, json, os, sys
from collections import defaultdict

import numpy as np
from scipy.stats import rankdata, wilcoxon

# E2SET=e3: scenario S3 (Rayleigh), U from e0_upper_bound_rayleigh.json; "nocsi:" marks the control without
# the local-CSI observation (4 topologies, seed 0).
# E2SET=il: imitation-only students (E4, --ppo-coef 0) as the main result; "ilppo:" marks the E2 distillation
# with the PPO term (imitation weight decaying to 0 at 50% of training).
# E2SET=e3il: S3 with the imitation-only students as the main result, "ilppo:" the RL-regularized students.
E3IL = os.environ.get("E2SET") == "e3il"
E3 = os.environ.get("E2SET") == "e3" or E3IL
IL = os.environ.get("E2SET") in ("il", "e3il")
DIRS = ({"e4_il_rayleigh_csi": "", "e3_rayleigh_csi": "ilppo:", "e3_rayleigh_rl_csi": "rl:"} if E3IL else
        {"e3_rayleigh_csi": "", "e3_rayleigh_nocsi": "nocsi:", "e3_rayleigh_rl_csi": "rl:"} if E3 else
        {"e4_il_only": "", "e4_il_central": "", "e2c_random_lp": "ilppo:", "e2c_random_rl_mappo": "rl:"} if IL else
        {"e2c_random_lp": "", "e2c_random_lp_msg2": "", "e2c_random_rl_mappo": "rl:"})
TEACHER, REF, DELTA, B = "lp_clock20", "exact_oracle", 5.0, 10000
# E2REF=U: express throughputs as rho = T / U_ep with U from experiments/e0_upper_bound.json (E0), so that
# differences are pp of U and the H3 margin is delta * U as defined in the manuscript.
USE_U = os.environ.get("E2REF") == "U" or E3
U = json.load(open("experiments/e0_upper_bound_rayleigh.json" if E3 else "experiments/e0_upper_bound.json")) if USE_U else None
REFNAME = "U" if USE_U else "exact oracle"
rows = defaultdict(dict)
for d, prefix in DIRS.items():
    for path in glob.glob(f"experiments/oracle_gap_results_{d}/jobs/*.json"):
        for r in json.load(open(path))["rows"]:
            pol = r["policy"]
            if "/" in pol:
                pol = prefix + pol
            rows[(r["topology"], r["seed"])][pol] = (r["throughput"], r.get("fidelity"))
topos = sorted({t for t, _ in rows})
# TEACHER=genie (S1 only): the LP teacher under the students' genie link adaptation, from
# experiments/teacher_genie_s1.json (teacher_genie_s1.py); the stored lp_clock20 used the MCS of the plan.
if os.environ.get("TEACHER") == "genie" and not E3:
    _tg = json.load(open("experiments/teacher_genie_s1.json"))
    for (t, s), d in rows.items():
        if TEACHER in d:
            assert d[TEACHER][0] == _tg[t][str(s)]["plan_mcs"], (t, s)
            d[TEACHER] = (_tg[t][str(s)]["genie"], None)


def per_topo(pol, what="pct"):
    """mean over seeds of: pct = 100 T/T_exact, kappa = 100 T/T_LP, fid = 100 F."""
    out = []
    for t in topos:
        v = []
        for (tt, s), d in rows.items():
            if tt != t or pol not in d or TEACHER not in d:
                continue
            if what == "pct":
                v.append(100 * d[pol][0] / (U[t]["U_ep"] if USE_U else d[REF][0]))
            elif what == "kappa":
                v.append(100 * d[pol][0] / d[TEACHER][0])
            else:
                v.append(100 * d[pol][1] if d[pol][1] is not None else np.nan)
        out.append(np.mean(v) if v else np.nan)
    return np.array(out)


rng = np.random.default_rng(0)


def boot(x):
    x = x[~np.isnan(x)]
    m = rng.choice(x, size=(B, len(x)), replace=True).mean(1)
    return x.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)


def rbc(d):
    d = d[d != 0]
    rk = rankdata(np.abs(d))
    wp, wm = rk[d > 0].sum(), rk[d < 0].sum()
    return (wp - wm) / (wp + wm)


def holm(ps):
    order = np.argsort(ps)
    adj, run = np.empty(len(ps)), 0.0
    for i, j in enumerate(order):
        run = max(run, min(1.0, (len(ps) - i) * ps[j]))
        adj[j] = run
    return adj


out = []
P = out.append
students = sorted({p for d in rows.values() for p in d
                   if "/" in p and not p.startswith(("rl:", "nocsi:", "ilppo:")) and "+ft" not in p})
P(f"{'E3 (S3 Rayleigh)' if E3 else 'E2 stage 2'}: random topologies {topos[0]}-{topos[-1]} (n = {len(topos)}), lambda = 5, "
  f"seeds {sorted({s for _, s in rows})}, teacher {TEACHER}, unit = topology")
P(f"\nThroughput in % of {REFNAME} / retention kappa in % of LP teacher / fidelity F, mean [95% bootstrap CI]")
for p in [TEACHER, "co_tdma"] + (["exact_oracle"] if USE_U else []) + students + sorted({p for d in rows.values() for p in d if p.startswith(("rl:", "ilppo:")) and "+ft" not in p}):
    if np.isnan(per_topo(p)).all():
        continue
    m, lo, hi = boot(per_topo(p))
    line = f"  {p:34s} T/ref {m:6.1f} [{lo:5.1f},{hi:5.1f}]"
    if "/" in p:
        k = boot(per_topo(p, "kappa"))
        f = boot(per_topo(p, "fid"))
        line += f" | kappa {k[0]:5.1f} [{k[1]:5.1f},{k[2]:5.1f}] | F {f[0]:5.1f} [{f[1]:5.1f},{f[2]:5.1f}]"
    P(line)


def family(name, pairs, alt="two-sided", shift=0.0):
    P(f"\n{name}")
    res = []
    for a, b in pairs:
        d = per_topo(a) - per_topo(b)
        ok = ~np.isnan(d)
        d = d[ok]
        m, lo, hi = boot(d)
        p = wilcoxon(d + shift, alternative=alt).pvalue
        res.append((a, b, m, lo, hi, int((d > 0).sum()), len(d), p, rbc(d + shift)))
    adj = holm(np.array([r[7] for r in res]))
    for r, pa in zip(res, adj):
        a, b, m, lo, hi, k, n, p, r_ = r
        P(f"  {a} - {b}: {m:+6.1f} pp [{lo:+.1f},{hi:+.1f}], {k}/{n} ahead, p = {p:.3g}, Holm p = {pa:.3g}, r = {r_:+.2f}")


rl = [(s, "rl:" + s) for s in students if any("rl:" + s in d for d in rows.values())]
family("H1 distilled vs RL-only (same information), two-sided Wilcoxon", rl)
family("H2 distilled vs Co-TDMA, two-sided Wilcoxon", [(s, "co_tdma") for s in students])
family(f"H3 non-inferiority to LP teacher: H0 T_LP - T_S >= delta (= {DELTA} pp of {REFNAME}); "
       "one-sided Wilcoxon on (T_S - T_LP + delta) > 0", [(s, TEACHER) for s in students], alt="greater", shift=DELTA)
if IL:
    family("Imitation only vs imitation + PPO (E2 distillation), two-sided Wilcoxon",
           [(s, "ilppo:" + s) for s in students])
if E3IL:
    pass
elif IL:
    family("Delta_obs sign: decentralized student vs centralized student (positive = decentralized delivers more)",
           [(s, "central+genie/" + s.split("/")[1]) for s in students if not s.startswith("central")
            and any("central+genie/" + s.split("/")[1] in d for d in rows.values())])
elif not E3:
    family("Message bits (H4, descriptive): distilled 2-bit student vs distilled MAPPO (b = 0), two-sided Wilcoxon",
           [("mappo_msg+genie/argmax", "mappo+genie/argmax"), ("mappo_msg+genie/sampled", "mappo+genie/sampled")])
    family("Delta_obs sign: decentralized student vs centralized student (positive = decentralized delivers more)",
           [(s, "central+genie/" + s.split("/")[1]) for s in students if not s.startswith("central")])
if E3 and not E3IL:
    def seed_pairs(a, b, keep=lambda t, sd: True):
        """descriptive per (topology, seed) pairs, both policies present"""
        out = []
        for (t, sd), d in sorted(rows.items()):
            if a in d and b in d and keep(t, sd):
                out.append(100 * (d[a][0] - d[b][0]) / U[t]["U_ep"])
        return np.array(out)
    for mode in ("argmax", "sampled"):
        d = seed_pairs(f"mappo+genie+ft/{mode}", f"mappo+genie/{mode}")
        if len(d):
            P(f"\nRL fine-tuning pilot (1000 episodes, L00-L03, 2 seeds), {mode}: {d.mean():+.1f} pp of U per pair "
              f"[{d.min():+.1f}, {d.max():+.1f}], {(d > 0).sum()}/{len(d)} pairs improved")
        d = seed_pairs(f"mappo+genie/{mode}", f"nocsi:mappo+genie/{mode}")
        if len(d):
            P(f"Local CSI vs no local CSI (distilled MAPPO, seed 0), {mode}: {d.mean():+.1f} pp of U "
              f"[{d.min():+.1f}, {d.max():+.1f}], {(d > 0).sum()}/{len(d)} topologies ahead")
    d = per_topo(TEACHER) - per_topo("co_tdma")
    m, lo, hi = boot(d)
    P(f"LP teacher - Co-TDMA: {m:+.1f} pp of U [{lo:+.1f},{hi:+.1f}], {(d > 0).sum()}/{len(d)} ahead, p = {wilcoxon(d).pvalue:.3g}")
P(f"\nLP teacher vs exact oracle (pp of {REFNAME})")
d = per_topo(TEACHER) - per_topo(REF)
m, lo, hi = boot(d)
P(f"  {TEACHER} - {REF}: {m:+.1f} pp [{lo:+.1f},{hi:+.1f}], {(d > 0).sum()}/{len(d)} ahead, p = {wilcoxon(d).pvalue:.3g}")
if USE_U:
    m, lo, hi = boot(per_topo(TEACHER))
    P(f"\nE0 ({'S3 Rayleigh' if E3 else 'S1'}): rho_LP = T_LP/U {m:.1f}% [{lo:.1f},{hi:.1f}], Delta_model = {100 - m:.1f} pp of U; "
      f"topologies with rho_LP > 100%: {int((per_topo(TEACHER) > 100).sum())}/{len(topos)}")
text = "\n".join(out)
print(text)
if len(sys.argv) > 1:
    open(sys.argv[1], "w").write(text + "\n")
