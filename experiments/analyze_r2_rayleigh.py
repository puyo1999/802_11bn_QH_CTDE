"""
experiments/analyze_r2_rayleigh.py
Stage R2: learners retrained under Rayleigh fading (oracle_gap_results_random_r2_rayleigh) against the LP
scheduler under the same fading, topologies, load and evaluation seeds (lp_robust_results, axis 'fading').
All values are % of the exact oracle of the same episode. Every learner is compared with the LP that uses the
same kind of link adaptation (ARF vs lp_arf, genie MCS vs lp_csi0) and with the best realizable LP (lp_outage).

    python experiments/analyze_r2_rayleigh.py
"""
import csv
import glob
import json
import os
from collections import defaultdict

import numpy as np
from scipy.stats import wilcoxon

R = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "experiments")
learn = defaultdict(dict)
for path in glob.glob(os.path.join(R, "oracle_gap_results_random_r2_rayleigh", "jobs", "*.json")):
    for r in json.load(open(path))["rows"]:
        learn[(r["topology"], r["seed"])][r["policy"]] = r["throughput"]
lp = defaultdict(dict)
for r in csv.DictReader(open(os.path.join(R, "lp_robust_results", "lp_robust.csv"))):
    if r["axis"] == "fading" and r["cond"] == "rayleigh" and float(r["load"]) == 5.0:
        lp[(r["topology"], int(r["seed"]))][r["policy"]] = float(r["throughput"])
        lp[(r["topology"], int(r["seed"]))]["exact_oracle"] = float(r["exact_oracle"])

keys = sorted(k for k in learn if "exact_oracle" in learn[k] and k in lp)
mismatch = [k for k in keys if abs(learn[k]["exact_oracle"] - lp[k]["exact_oracle"]) > 1]
print(f"pairs (topology, seed): {len(keys)}; exact-oracle mismatch between runs: {mismatch}")
learners = sorted({p for k in keys for p in learn[k] if "+" in p})
lps = ["lp_outage", "lp_olla", "lp_plan", "lp_arf", "lp_csi0"]
refs = ["co_tdma", "oracle", "greedy"]
table = defaultdict(lambda: defaultdict(list))
for k in keys:
    o = learn[k]["exact_oracle"]
    for p in learners + refs:
        if p in learn[k]:
            table[k[0]][p].append(100 * learn[k][p] / o)
    for p in lps:
        table[k[0]][p].append(100 * lp[k][p] / lp[k]["exact_oracle"])
cols = refs + lps + learners
print("topology " + " ".join(f"{c:>24s}" for c in cols))
for t in sorted(table):
    print(f"{t:8s} " + " ".join(f"{np.mean(table[t][c]):24.1f}" if table[t][c] else f"{'-':>24s}" for c in cols))
print("mean     " + " ".join(f"{np.mean([v for t in table for v in table[t][c]]):24.1f}" if any(table[t][c] for t in table)
                           else f"{'-':>24s}" for c in cols))
# Each learner against the LP with the same kind of link adaptation, and against the best realizable LP.
MATCHED = {"arf": ["lp_arf", "lp_outage"], "genie": ["lp_csi0", "lp_outage"]}
for p in learners:
    mcs = p.split("+")[1].split("/")[0]
    for ref in MATCHED.get(mcs, ["lp_outage"]):
        d = np.array([100 * learn[k][p] / learn[k]["exact_oracle"] - 100 * lp[k][ref] / lp[k]["exact_oracle"]
                      for k in keys if p in learn[k]])
        p_value = wilcoxon(d).pvalue if len(d) > 1 and np.any(d != 0) else float("nan")
        print(f"{p:26s} - {ref:9s}: mean {d.mean():+.1f}pt, learner ahead in {(d > 0).sum()}/{len(d)} "
              f"(topology, seed) pairs, Wilcoxon signed-rank p = {p_value:.2g}")
# Gain from perfect link adaptation (genie - ARF), for each learner and for the LP, on the same (topology, seed):
# does the learner turn better link adaptation into as much throughput as the LP does?
print("\ngain from genie MCS over ARF (pt of exact oracle), learner vs LP (lp_csi0 - lp_arf), same pairs")
for algo, mode in sorted({(p.split("+")[0], p.split("/")[1]) for p in learners}):
    g, a = f"{algo}+genie/{mode}", f"{algo}+arf/{mode}"
    ks = [k for k in keys if g in learn[k] and a in learn[k]]
    if not ks:
        continue
    gain_l = np.array([100 * (learn[k][g] - learn[k][a]) / learn[k]["exact_oracle"] for k in ks])
    gain_lp = np.array([100 * (lp[k]["lp_csi0"] - lp[k]["lp_arf"]) / lp[k]["exact_oracle"] for k in ks])
    d = gain_l - gain_lp
    p_value = wilcoxon(d).pvalue if len(d) > 1 and np.any(d != 0) else float("nan")
    print(f"{algo + '/' + mode:16s}: learner {gain_l.mean():+.1f}pt, LP {gain_lp.mean():+.1f}pt, "
          f"learner - LP {d.mean():+.1f}pt, learner gain larger in {(d > 0).sum()}/{len(d)} pairs, "
          f"Wilcoxon p = {p_value:.2g}")
