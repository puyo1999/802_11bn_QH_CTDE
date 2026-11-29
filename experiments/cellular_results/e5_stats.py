"""Paired statistics of E5 (e5_D10_K2_delay4_v3_E300_g0.json): differences over drops with t-based 95% CIs,
and the plateau of the training curves (learn_jobs/)."""
import json, os
import numpy as np
from scipy import stats

R = os.path.dirname(os.path.abspath(__file__))
S = json.load(open(os.path.join(R, "e5_D10_K2_delay4_v3_E300_g0.json")))["summary"]
CONFIGS = ["C3U2", "C3U4", "C7U2", "C7U4"]


def per(cfg, key, drops):
    t = S[cfg]["table"][key]
    return np.array([t[str(d)] for d in drops])


def ci(x):
    x = np.asarray(x, float)
    if len(x) < 2:
        return round(float(x.mean()), 2), None, None
    s = x.std(ddof=1)
    h = stats.t.ppf(0.975, len(x) - 1) * s / np.sqrt(len(x))
    t = x.mean() / (s / np.sqrt(len(x))) if s > 0 else np.nan
    return round(float(x.mean()), 2), round(float(h), 2), round(float(t), 1)


def curve(cfg, learner, drop):
    c, u = int(cfg[1]), int(cfg[3])
    e = 600 if learner == "central_shared" else 300
    name = f"d{drop}_delay4_v3_{learner}_ideal_E{e}_L400_s0_g0"
    if (c, u) != (3, 4):
        name += f"_C{c}U{u}"
    return np.array(json.load(open(os.path.join(R, "learn_jobs", name + ".json")))["curve"])


out = {}
D10, D2 = range(10), range(2)
for cfg in CONFIGS:
    o = {}
    orc = per(cfg, "oracle", D10)
    for ref in ("full_reuse", "greedy_muting", "causal_full_reuse", "causal_greedy"):
        o[ref] = ci(per(cfg, ref, D10))
        o[f"oracle_minus_{ref}"] = ci(orc - per(cfg, ref, D10))
    o["greedy_minus_full_reuse"] = ci(per(cfg, "greedy_muting", D10) - per(cfg, "full_reuse", D10))
    best_causal = np.maximum(per(cfg, "causal_full_reuse", D10), per(cfg, "causal_greedy", D10))
    o["better_causal"] = ci(best_causal)
    o["better_causal_is_greedy"] = int(sum(per(cfg, "causal_greedy", D10) >= per(cfg, "causal_full_reuse", D10)))
    for how in ("argmax", "sampled"):
        m = per(cfg, f"mappo|{how}", D10)
        o[f"mappo_{how}"] = ci(m)
        o[f"mappo_{how}_minus_better_causal"] = ci(m - best_causal)
        o[f"mappo_{how}_minus_causal_full_reuse"] = ci(m - per(cfg, "causal_full_reuse", D10))
    o["mappo_argmax_minus_sampled"] = ci(per(cfg, "mappo|argmax", D10) - per(cfg, "mappo|sampled", D10))
    # plateau: mean training return of episodes 251-300 relative to 201-250 (%)
    pl = [100 * (curve(cfg, "mappo", d)[250:].mean() / curve(cfg, "mappo", d)[200:250].mean() - 1) for d in D10]
    o["mappo_curve_last50_vs_prev50_pct"] = ci(pl)
    if "central_shared|argmax" in S[cfg]["table"]:
        for how in ("argmax", "sampled"):
            cen = per(cfg, f"central_shared|{how}", D2)
            o[f"central_{how}"] = [round(float(x), 2) for x in cen]
            o[f"central_{how}_minus_mappo_{how}"] = [round(float(x), 2) for x in cen - per(cfg, f"mappo|{how}", D2)]
            o[f"central_{how}_minus_better_causal"] = [round(float(x), 2) for x in cen - best_causal[:2]]
            o[f"central_{how}_minus_full_reuse"] = [round(float(x), 2) for x in cen - per(cfg, "full_reuse", D2)]
        o["central_opt_gap"] = [round(float(100 - x), 2) for x in per(cfg, "central_shared|argmax", D2)]
        o["central_train_minutes"] = [round(float(x), 1) for x in per(cfg, "central_shared|train_minutes", D2)]
        o["central_curve_last100_vs_prev100_pct"] = [
            round(float(100 * (curve(cfg, "central_shared", d)[500:].mean()
                               / curve(cfg, "central_shared", d)[400:500].mean() - 1)), 2) for d in D2]
    o["mappo_train_minutes_median"] = round(float(np.median(per(cfg, "mappo|train_minutes", D10))), 1)
    out[cfg] = o

# difference of the oracle headroom over greedy muting between C = 7 and C = 3 (same U, same drop indices)
for u in (2, 4):
    out[f"headroom_greedy_C7_minus_C3_U{u}"] = ci(
        (per(f"C7U{u}", "oracle", D10) - per(f"C7U{u}", "greedy_muting", D10))
        - (per(f"C3U{u}", "oracle", D10) - per(f"C3U{u}", "greedy_muting", D10)))

json.dump(out, open(os.path.join(R, "e5_stats.json"), "w"), indent=1)
for k, v in out.items():
    if isinstance(v, dict):
        print(f"== {k}")
        for kk, vv in v.items():
            print(f"  {kk:>42}: {vv}")
    else:
        print(f"{k}: {v}")
