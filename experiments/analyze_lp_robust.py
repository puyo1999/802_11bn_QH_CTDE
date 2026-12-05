"""experiments/analyze_lp_robust.py
Summary of experiments/lp_robust.py (% of the exact oracle) next to the stored learner results.

    python experiments/analyze_lp_robust.py
"""
import csv, collections, numpy as np, sys
import os
R = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "experiments") + "/"
rows = list(csv.DictReader(open(R + "lp_robust_results/lp_robust.csv")))
def grp(r): return "ref" if r["topology"].startswith("T") else "rand"
agg = collections.defaultdict(list)
for r in rows:
    c = r["cond"].split("/")[0]
    o = float(r["exact_oracle"])
    agg[(r["axis"], grp(r), r["load"], c, r["policy"])].append(100 * float(r["throughput"]) / o)
    agg[(r["axis"], grp(r), r["load"], c, "co_tdma")].append(100 * float(r["co_tdma"]) / o)
for axis in ("meas", "fading", "traffic", "mobility"):
    print("=====", axis)
    keys = sorted({k[1:4] for k in agg if k[0] == axis})
    for g, load, c in keys:
        pols = sorted({k[4] for k in agg if k[:4] == (axis, g, load, c)})
        print(f"  {g:4s} λ={load} {c:14s} " + " ".join(f"{p}={np.mean(agg[(axis,g,load,c,p)]):.1f}" for p in pols))
# learner references
def lrn(path, topos=None):
    d = collections.defaultdict(dict)
    for r in csv.DictReader(open(path)):
        d[(r["load"], r["topology"], r["seed"])][r["policy"]] = float(r["throughput"])
    out = collections.defaultdict(list)
    for (load, t, s), p in d.items():
        if topos and t not in topos: continue
        for k, v in p.items():
            if "/sampled" in k or k == "co_tdma":
                out[(load, k)].append(100 * v / p["exact_oracle"])
    return {k: round(np.mean(v), 1) for k, v in sorted(out.items())}
print("learners, no mismatch, T1 T3-T6:", lrn(R + "oracle_gap_results_envv2_full/oracle_gap.csv"))
print("learners, rayleigh, T3 T6:", lrn(R + "oracle_gap_results_envv2_fading/oracle_gap.csv"))
st = collections.defaultdict(list)
for r in csv.DictReader(open(R + "staleness_results/staleness.csv")):
    st[(r["learner"], r["shift_m"])].append(100 * float(r["sampled"]) / float(r["exact_oracle"]))
print("learners staleness T3 T4 T6 λ8:", {k: round(np.mean(v), 1) for k, v in sorted(st.items())})
