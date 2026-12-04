"""Paired statistics of E5c (e5c_D3_E1000_delay4_v3.json) against the 1000-episode MAPPO of E5b (mappo_long,
same drops 0-2 and seeds) and causal greedy muting of E5. Differences over 3 drops with t-based 95% CIs (2 df,
so wide); output e5c_stats.json."""
import json, os
import numpy as np
from scipy import stats

R = os.path.dirname(os.path.abspath(__file__))
C = json.load(open(os.path.join(R, "e5c_D3_E1000_delay4_v3.json")))["summary"]
B = json.load(open(os.path.join(R, "e5b_D10_L5_E1000_delay4_v3.json")))["summary"]
D = ["0", "1", "2"]


def ci(x):
    x = np.asarray(x, float)
    h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return [round(float(x.mean()), 2), round(float(h), 2)]


def g(t, key, what="geo_rel"):
    return np.array([t[key][d][what] for d in D])


out = {}
for cfg in ("C7U2", "C7U4"):
    o, cg = {}, g(B[cfg], "causal_greedy")
    for how in ("argmax", "sampled"):
        base = g(B[cfg], f"mappo_long|{how}")
        o[f"E1000_{how}"] = ci(base)
        o[f"E1000_{how}_mute"] = ci(100 * g(B[cfg], f"mappo_long|{how}", "mute_share"))
        for v in ("batch8", "ent", "pa", "diff"):
            x = g(C[cfg], f"{v}|{how}")
            o[f"{v}_{how}"] = ci(x)
            o[f"{v}_{how}_minus_E1000"] = ci(x - base)
            o[f"{v}_{how}_minus_causal_greedy"] = ci(x - cg)
            o[f"{v}_{how}_mute"] = ci(100 * g(C[cfg], f"{v}|{how}", "mute_share"))
    o["causal_greedy"] = ci(cg)
    o["causal_greedy_mute"] = ci(100 * g(B[cfg], "causal_greedy", "mute_share"))
    out[cfg] = o
json.dump(out, open(os.path.join(R, "e5c_stats.json"), "w"), indent=1)
for cfg, o in out.items():
    print("==", cfg)
    for k, v in o.items():
        print(f"  {k:36s} {v}")
