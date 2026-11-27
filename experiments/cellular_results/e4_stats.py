"""Paired statistics of E4 (e4_R20_D5_delay4_v3_E300_g0.json): differences over drops with t-based 95% CIs."""
import json, os
import numpy as np
from scipy import stats

R = os.path.dirname(os.path.abspath(__file__))
S = json.load(open(os.path.join(R, "e4_R20_D5_delay4_v3_E300_g0.json")))["summary"]


def per(key, metric, drops):
    pd = S[key]["per_drop"]
    return np.array([pd[str(d)][metric] for d in drops])


def ci(x):
    x = np.asarray(x, float)
    h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    t = x.mean() / (x.std(ddof=1) / np.sqrt(len(x))) if x.std(ddof=1) > 0 else np.nan
    return round(float(x.mean()), 2), round(float(h), 2), round(float(t), 1)


out = {}
D20, D5 = range(20), range(5)
metric = {"pf": "geo_rel", "throughput": "thr_rel"}
for obj, m in metric.items():
    o = {}
    orc = per(f"{obj}|oracle|ideal", m, D20)
    for ref in ("full_reuse", "greedy_muting", "causal_full_reuse", "causal_greedy", "cluster_tdma"):
        o[f"oracle_minus_{ref}"] = ci(orc - per(f"{obj}|{ref}|ideal", m, D20))
        o[f"{ref}_ideal"] = ci(per(f"{obj}|{ref}|ideal", m, D20))
        o[f"{ref}_olla"] = ci(per(f"{obj}|{ref}|olla", m, D20))
    o["oracle_olla"] = ci(per(f"{obj}|oracle|olla", m, D20))
    o["oracle_over_tdma"] = ci(orc / per(f"{obj}|cluster_tdma|ideal", m, D20))
    for mode in ("ideal", "olla"):
        lm = per(f"{obj}|mappo|argmax|{mode}", m, D5)
        best = np.maximum(per(f"{obj}|causal_full_reuse|{mode}", m, D5), per(f"{obj}|causal_greedy|{mode}", m, D5))
        o[f"mappo_{mode}"] = ci(lm)
        o[f"mappo_minus_best_causal_{mode}"] = ci(lm - best)
        o[f"best_causal_{mode}_D5"] = ci(best)
    o["mappo_olla_gap"] = ci(per(f"{obj}|mappo|argmax|ideal", m, D5) - per(f"{obj}|mappo|argmax|olla", m, D5))
    o["oracle_olla_gap"] = ci(orc - per(f"{obj}|oracle|olla", m, D20))
    out[obj] = o
# cross-objective: price of fairness and service
out["pf_oracle_throughput_share"] = ci(per("pf|oracle|ideal", "thr_rel", D20))
out["zero_share_thr_oracle"] = ci(100 * per("throughput|oracle|ideal", "zero_rate_share", D20))
out["zero_share_thr_mappo"] = ci(100 * per("throughput|mappo|argmax|ideal", "zero_rate_share", D5))
out["zero_share_thr_mappo_sampled"] = ci(100 * per("throughput|mappo|sampled|ideal", "zero_rate_share", D5))
out["zero_share_thr_tdma"] = ci(100 * per("throughput|cluster_tdma|ideal", "zero_rate_share", D20))
out["p5_pf_oracle"] = ci(per("pf|oracle|ideal", "p5_rate", D20))
out["p5_pf_full_reuse_minus_oracle"] = ci(per("pf|full_reuse|ideal", "p5_rate", D20) - per("pf|oracle|ideal", "p5_rate", D20))
out["p5_pf_greedy_minus_oracle"] = ci(per("pf|greedy_muting|ideal", "p5_rate", D20) - per("pf|oracle|ideal", "p5_rate", D20))
out["p5_thr_oracle"] = ci(per("throughput|oracle|ideal", "p5_rate", D20))
out["thr_oracle_drops_with_zero_gain_over_full_reuse"] = int(np.sum(np.isclose(per("throughput|oracle|ideal", "thr_rel", D20), per("throughput|full_reuse|ideal", "thr_rel", D20), atol=1e-6)))
json.dump(out, open(os.path.join(R, "e4_stats.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
