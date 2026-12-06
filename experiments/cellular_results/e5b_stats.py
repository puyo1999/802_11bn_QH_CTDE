"""Paired statistics of E5b (e5b_D10_L5_E1000_delay4_v3.json) against E5 (e5_D10_K2_delay4_v3_E300_g0.json):
reproducibility of the retrained MAPPO, 1000 vs 300 episodes, the cross-cell observation, and mute shares.
Differences over drops with t-based 95% CIs; output e5b_stats.json."""
import json, os
import numpy as np
from scipy import stats

R = os.path.dirname(os.path.abspath(__file__))
E5 = json.load(open(os.path.join(R, "e5_D10_K2_delay4_v3_E300_g0.json")))["summary"]
B = json.load(open(os.path.join(R, "e5b_D10_L5_E1000_delay4_v3.json")))["summary"]


def ci(x):
    x = np.asarray(x, float)
    s = x.std(ddof=1)
    h = stats.t.ppf(0.975, len(x) - 1) * s / np.sqrt(len(x))
    return [round(float(x.mean()), 2), round(float(h), 2)]


def e5(cfg, key, drops):
    return np.array([E5[cfg]["table"][key][str(d)] for d in drops])


def b(cfg, key, drops, what="geo_rel"):
    return np.array([B[cfg][key][str(d)][what] for d in drops])


out = {}
for cfg in ("C7U2", "C7U4", "C3U4"):
    o, D5, D10 = {}, range(5), range(10)
    if cfg != "C3U4":
        cg = e5(cfg, "causal_greedy", D10)
        o["check_causal_greedy_same_as_E5"] = float(np.abs(b(cfg, "causal_greedy", D10) - cg).max())
        for k in B[cfg]:
            n = len(B[cfg][k])
            o[f"mute_{k}"] = ci(100 * b(cfg, k, [int(d) for d in B[cfg][k]], "mute_share")) if n > 1 else None
        for how in ("argmax", "sampled"):
            o[f"rerun_minus_E5_{how}"] = ci(b(cfg, f"mappo_rerun|{how}", D5) - e5(cfg, f"mappo|{how}", D5))
            o[f"long_minus_rerun_{how}"] = ci(b(cfg, f"mappo_long|{how}", D5) - b(cfg, f"mappo_rerun|{how}", D5))
            o[f"long_minus_E5_{how}"] = ci(b(cfg, f"mappo_long|{how}", D5) - e5(cfg, f"mappo|{how}", D5))
            o[f"cross_minus_E5_{how}"] = ci(b(cfg, f"mappo_cross|{how}", D10) - e5(cfg, f"mappo|{how}", D10))
            o[f"cross_minus_causal_greedy_{how}"] = ci(b(cfg, f"mappo_cross|{how}", D10) - cg)
            o[f"long_minus_causal_greedy_{how}"] = ci(b(cfg, f"mappo_long|{how}", D5) - cg[:5])
            o[f"cross_mute_minus_rerun_mute_{how}"] = ci(100 * (b(cfg, f"mappo_cross|{how}", D5, "mute_share")
                                                               - b(cfg, f"mappo_rerun|{how}", D5, "mute_share")))
    else:
        for how in ("argmax", "sampled"):
            o[f"cross_minus_E5_{how}"] = ci(b(cfg, f"mappo_cross|{how}", D10) - e5(cfg, f"mappo|{how}", D10))
            o[f"cross_{how}"] = ci(b(cfg, f"mappo_cross|{how}", D10))
            o[f"E5_mappo_{how}"] = ci(e5(cfg, f"mappo|{how}", D10))
    out[cfg] = o
json.dump(out, open(os.path.join(R, "e5b_stats.json"), "w"), indent=1)
for cfg, o in out.items():
    print("==", cfg)
    for k, v in o.items():
        print(f"  {k:42s} {v}")
