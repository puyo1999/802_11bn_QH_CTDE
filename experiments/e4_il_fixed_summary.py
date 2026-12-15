"""Paper 4: imitation-only students on T1 T5 T6 (5 seeds) vs RL-regularized distillation and RL only.
Seeds are the units (descriptive). kappa = T / T_lp_clock20 (%), F (%), mean over seeds; pairs ahead counted per
(topology, seed). usage: python experiments/e4_il_fixed_summary.py [out.txt]"""
import glob, json, sys
from collections import defaultdict
import numpy as np
DIRS = {"e4_il_fixed": "", "e2c_lp": "ilppo:", "e2c_rl_mappo": "rl:"}
rows = defaultdict(dict)
for d, pre in DIRS.items():
    for path in glob.glob(f"experiments/oracle_gap_results_{d}/jobs/*.json"):
        for r in json.load(open(path))["rows"]:
            pol = (pre + r["policy"]) if "/" in r["policy"] else r["policy"]
            rows[(r["topology"], r["seed"])][pol] = (r["throughput"], r.get("fidelity"))
import os
if os.environ.get("TEACHER") == "genie":  # LP teacher under the students' genie link adaptation (teacher_genie_s1.py)
    _tg = json.load(open("experiments/teacher_genie_s1.json"))
    for (t, s), d in rows.items():
        if "lp_clock20" in d and t in _tg:
            assert d["lp_clock20"][0] == _tg[t][str(s)]["plan_mcs"], (t, s)
            d["lp_clock20"] = (_tg[t][str(s)]["genie"], None)
out = []
pols = ["mappo+genie/argmax", "mappo+genie/sampled", "central+genie/argmax", "central+genie/sampled",
        "ilppo:mappo+genie/argmax", "ilppo:central+genie/argmax", "rl:mappo+genie/argmax", "rl:mappo+genie/sampled", "co_tdma"]
for t in ("T1", "T5", "T6"):
    seeds = sorted(s for (tt, s) in rows if tt == t and "mappo+genie/argmax" in rows[(tt, s)])
    out.append(f"{t} (seeds {seeds})")
    for p in pols:
        k = [100 * rows[(t, s)][p][0] / rows[(t, s)]["lp_clock20"][0] for s in seeds if p in rows[(t, s)]]
        f = [100 * rows[(t, s)][p][1] for s in seeds if p in rows[(t, s)] and rows[(t, s)][p][1] is not None]
        if k:
            out.append(f"  {p:28s} kappa {np.mean(k):6.1f} (n={len(k)})" + (f"  F {np.mean(f):5.1f}" if f else ""))
for a, b in (("mappo+genie/argmax", "ilppo:mappo+genie/argmax"), ("mappo+genie/argmax", "rl:mappo+genie/argmax"),
             ("mappo+genie/sampled", "rl:mappo+genie/sampled"), ("central+genie/argmax", "ilppo:central+genie/argmax")):
    d = [rows[k][a][0] - rows[k][b][0] for k in rows if a in rows[k] and b in rows[k]]
    out.append(f"{a} - {b}: {sum(x > 0 for x in d)}/{len(d)} topology-seed pairs ahead")
text = "\n".join(out); print(text)
if len(sys.argv) > 1: open(sys.argv[1], "w").write(text + "\n")
