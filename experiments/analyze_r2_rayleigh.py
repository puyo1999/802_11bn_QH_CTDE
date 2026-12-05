"""
experiments/analyze_r2_rayleigh.py
Stage R2: learners retrained under Rayleigh fading (oracle_gap_results_random_r2_rayleigh) against the LP
scheduler under the same fading, topologies, load and evaluation seeds (lp_robust_results, axis 'fading').
All values are % of the exact oracle of the same episode.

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
best_lp = {k: 100 * lp[k]["lp_outage"] / lp[k]["exact_oracle"] for k in keys}
for p in learners:
    d = np.array([100 * learn[k][p] / learn[k]["exact_oracle"] - best_lp[k] for k in keys if p in learn[k]])
    p_value = wilcoxon(d).pvalue if len(d) > 1 else float("nan")
    print(f"{p:26s} - lp_outage: mean {d.mean():+.1f}pt, learner ahead in {(d > 0).sum()}/{len(d)} (topology, seed) pairs, "
          f"Wilcoxon signed-rank p = {p_value:.2g}")
