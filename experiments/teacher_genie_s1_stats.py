"""Statistics of S1 with the LP teacher under genie link adaptation (teacher_genie_s1.json); random topologies
L00-L19, two seeds, topology as unit. usage: python experiments/teacher_genie_s1_stats.py > experiments/teacher_genie_s1_stats.txt"""
import json
import os

import numpy as np
from scipy.stats import wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__))
TG = json.load(open(os.path.join(HERE, "teacher_genie_s1.json")))
U = json.load(open(os.path.join(HERE, "e0_upper_bound.json")))
rng = np.random.default_rng(0)


def ci(x):
    b = [rng.choice(x, len(x)).mean() for _ in range(10_000)]
    return np.percentile(b, [2.5, 97.5])


def row(d, pol, topo, s):
    f = os.path.join(HERE, d, "jobs", f"learner_5.0_{topo}_{s}_{pol.split('+')[0]}_genie.json")
    return {r["policy"]: r for r in json.load(open(f))["rows"]}[pol]


def base(topo, s, name):
    f = os.path.join(HERE, "oracle_gap_results_e4_il_only", "jobs", f"baselines_5.0_{topo}_{s}.json")
    return {r["policy"]: r["throughput"] for r in json.load(open(f))["rows"]}[name]


topos = [f"L{i:02d}" for i in range(20)]
u = np.array([U[t]["U_ep"] for t in topos])
tp = np.array([np.mean([TG[t][str(s)]["plan_mcs"] for s in (0, 1)]) for t in topos])
tg = np.array([np.mean([TG[t][str(s)]["genie"] for s in (0, 1)]) for t in topos])
chk = np.array([np.mean([base(t, s, "lp_clock20") for s in (0, 1)]) for t in topos])
assert np.allclose(tp, chk), "plan-MCS teacher does not reproduce the stored lp_clock20"
print("== S1, L00-L19, lambda=5, 2 seeds, topology as unit; teacher under genie link adaptation (same as the students)")
print(f"rho LP plan MCS {100*np.mean(tp/u):.2f}  genie {100*np.mean(tg/u):.2f}  "
      f"(genie - plan {100*np.mean((tg-tp)/u):+.2f} pp of U, CI {np.round(100*ci((tg-tp)/u),2)}, "
      f"higher on {(tg>tp).sum()}/20, equal {(tg==tp).sum()}/20); episodes above U: {(np.array([[TG[t][str(s)]['genie'] for s in (0,1)] for t in topos]) > u[:,None]).sum()}")
for d, pol, lab in (("oracle_gap_results_e4_il_only", "mappo+genie", "MAPPO distilled"),
                    ("oracle_gap_results_e4_il_central", "central+genie", "central distilled")):
    for mode in ("argmax", "sampled"):
        x = np.array([np.mean([row(d, f"{pol}/{mode}", t, s)["throughput"] for s in (0, 1)]) for t in topos])
        f = np.array([np.mean([row(d, f"{pol}/{mode}", t, s)["fidelity"] for s in (0, 1)]) for t in topos])
        k_p, k_g = np.mean(x / tp), np.mean(x / tg)
        dg = (x - tg) / u
        p2 = wilcoxon(dg).pvalue if np.any(dg != 0) else 1.0
        p_ni = wilcoxon(tg - x - 0.05 * u, alternative="less").pvalue
        print(f"{lab:18s} {mode:7s} rho {100*np.mean(x/u):.2f}  kappa plan {100*k_p:.2f}  kappa genie {100*k_g:.2f} "
              f"CI {np.round(100*ci(x/tg),2)}  min {100*np.min(x/tg):.2f}  F {100*f.mean():.1f} | "
              f"student - teacher(genie) {100*dg.mean():+.2f} pp CI {np.round(100*ci(dg),2)} above {(dg>0).sum()} "
              f"below {(dg<0).sum()} p2={p2:.2g} | NI(delta=5%) p={p_ni:.2g}")
        if lab.startswith("MAPPO") and mode == "argmax":
            xm = x
        if lab.startswith("central") and mode == "argmax":
            xc = x
print(f"decomposition (argmax, genie teacher): 1-rho {100*np.mean(1-xm/u):.2f} = model {100*np.mean(1-tg/u):.2f} "
      f"+ imit {100*np.mean((tg-xc)/u):+.2f} + obs {100*np.mean((xc-xm)/u):+.2f}")
