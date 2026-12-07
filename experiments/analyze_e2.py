"""Paper 4 E2: retention of distilled students relative to the LP teacher.

usage: python experiments/analyze_e2.py [out.txt]           (lp_mw teacher, stage 1)
       E2SET=clock python experiments/analyze_e2.py [out.txt]   (lp_clock teacher with ClockObs)

Reads the job files of
  oracle_gap_results_e2_lp        central / mappo distilled from the LP teacher
  oracle_gap_results_e2_lp_msg2   2-bit message student with intention messages, distilled
  oracle_gap_results_e2_rl_msg2   2-bit message student trained by RL alone (H1 baseline)
and pairs every policy with the LP teacher (lp_mw) of the same (load, topology, seed) episode.

kappa = T / T_LP (retention), F = fraction of AP decisions equal to the teacher's (fidelity).
H1: distilled 2-bit vs RL-only 2-bit; H2: distilled vs Co-TDMA; H3: T_LP - T < delta * U with U
approximated here by the exact oracle (E0 computes U; this file reports delta in pp of exact oracle).
"""
import glob, json, os, sys
from collections import defaultdict

import numpy as np
from scipy.stats import wilcoxon

if os.environ.get("E2SET") == "random":
    DIRS = {"e2c_random_lp": "", "e2c_random_lp_msg2": "", "e2c_random_rl_mappo": "rl:"}
    TEACHER = "lp_clock20"
elif os.environ.get("E2SET") == "clock":
    DIRS = {"e2c_lp": "", "e2c_lp_msg2": "", "e2c_rl_mappo": "rl:"}
    TEACHER = "lp_clock20"
else:
    DIRS = {"e2_lp": "", "e2_lp_msg2": "", "e2_rl_msg2": "rl:"}
    TEACHER = "lp_mw"
DELTA = 5.0
UNIT = os.environ.get("E2UNIT", "pair")   # "topology": average the seeds of a topology first (design, n = 20)
rows = defaultdict(dict)   # (load, topo, seed) -> policy -> (thp, fidelity)
for d, prefix in DIRS.items():
    for path in glob.glob(f"experiments/oracle_gap_results_{d}/jobs/*.json"):
        for r in json.load(open(path))["rows"]:
            pol = r["policy"]
            if "/" in pol:
                pol = prefix + pol
            rows[(r["load"], r["topology"], r["seed"])][pol] = (r["throughput"], r.get("fidelity"))
keys = sorted(k for k in rows if TEACHER in rows[k])
students = sorted({p for k in keys for p in rows[k] if "/" in p})
out = []
P = out.append
P(f"pairs with LP teacher: {len(keys)}  ({sorted({k[1] for k in keys})}, seeds {sorted({k[2] for k in keys})})")


def val(k, p):
    return rows[k][p][0] if p in rows[k] else np.nan


P(f"test unit: {UNIT}")
P("\nper topology, mean over seeds: throughput as % of LP teacher (kappa), fidelity F in brackets")
topos = sorted({k[1] for k in keys})
cols = ["exact_oracle", "co_tdma"] + (["lp_mw"] if TEACHER != "lp_mw" else []) + students
P(f"{'topology':10s}" + "".join(f"{c[:24]:>26s}" for c in cols))
for t in topos:
    ks = [k for k in keys if k[1] == t]
    line = f"{t:10s}"
    for c in cols:
        kap = [100 * val(k, c) / val(k, TEACHER) for k in ks if c in rows[k]]
        fid = [rows[k][c][1] for k in ks if c in rows[k] and rows[k][c][1] is not None]
        line += f"{np.mean(kap):14.1f}" + (f" [{100*np.mean(fid):5.1f}]" if fid else " " * 8) + "    " if kap else f"{'-':>26s}"
    P(line)


def paired(a, b, label, one_sided_margin=None):
    ks = [k for k in keys if a in rows[k] and b in rows[k]]
    if not ks:
        return
    ref = np.array([val(k, "exact_oracle") for k in ks])
    d = np.array([100 * (val(k, a) - val(k, b)) / r for k, r in zip(ks, ref)])
    if UNIT == "topology":
        groups = defaultdict(list)
        for k, x in zip(ks, d):
            groups[(k[0], k[1])].append(x)
        d = np.array([np.mean(v) for v in groups.values()])
    if one_sided_margin is None:
        p = wilcoxon(d).pvalue if len(d) > 1 and np.any(d != 0) else float("nan")
        P(f"{label:58s}: {d.mean():+6.1f} pp of exact oracle, {int((d > 0).sum())}/{len(d)} pairs ahead, Wilcoxon p = {p:.3g}")
    else:
        dm = d + one_sided_margin   # H3: student - LP > -delta  <=>  d + delta > 0
        p = wilcoxon(dm, alternative="greater").pvalue if len(d) > 1 else float("nan")
        P(f"{label:58s}: {d.mean():+6.1f} pp, non-inferiority (delta={one_sided_margin}) one-sided p = {p:.3g}, n = {len(d)}")


P("\nH1: distilled student vs RL-only student with the same information")
for rl in [s for s in students if s.startswith("rl:")]:
    paired(rl[3:], rl, f"  {rl[3:]} vs {rl}")
P("\nH2: distilled students vs Co-TDMA")
for s in students:
    if not s.startswith("rl:"):
        paired(s, "co_tdma", f"  {s}")
P("\nH3: distilled students vs LP teacher (non-inferiority)")
for s in students:
    if not s.startswith("rl:"):
        paired(s, TEACHER, f"  {s}", one_sided_margin=DELTA)
P("\nLP teacher vs exact oracle")
paired(TEACHER, "exact_oracle", f"  {TEACHER} - exact_oracle")
print("\n".join(out))
if len(sys.argv) > 1:
    open(sys.argv[1], "w").write("\n".join(out) + "\n")
