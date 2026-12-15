"""Summary of experiments/extension_checks (Paper 4 extensions A and B). Differences in pp of U, paired over topologies."""
import glob
import json
import os

import numpy as np
from scipy.stats import wilcoxon

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "extension_checks")
# TEACHER=genie: S1 teacher references under the students' GenieMCS (genie_rebase_checks.py)
GENIE = os.environ.get("TEACHER") == "genie"


def _gref(topo, P):
    """the S1 LP teacher with cycle P under GenieMCS: delay records of tdelay_genie."""
    return json.load(open(f"{D}/tdelay_genie/{topo}.json"))[f"lp_clock_P{P}"]
rng = np.random.default_rng(0)


def ci(x):
    x = np.asarray(x, dtype=float)
    b = rng.choice(x, (10000, len(x))).mean(1)
    return f"{x.mean():+.2f} [{np.percentile(b, 2.5):+.2f}, {np.percentile(b, 97.5):+.2f}]"


def p(x):
    x = np.asarray(x)
    return wilcoxon(x).pvalue if np.any(x != 0) else 1.0


def m(rs, key="thp"):
    return float(np.mean([r[key] for r in rs]))


def adapt():
    R = {os.path.basename(f)[:3]: json.load(open(f)) for f in sorted(glob.glob(f"{D}/adapt/*_0.json"))}
    if not R:
        return
    print(f"== A: channel-adaptive teacher, S3, n={len(R)}, seed 0, 10 episodes; rho = T / U (%)")
    for k in ("lp", "adaptive", "student_argmax", "student_sampled", "exact_oracle", "co_tdma"):
        rho = [100 * m(r[k]) / r["U_ep"] for r in R.values()]
        print(f"{k:16s} rho {np.mean(rho):6.2f} (min {np.min(rho):5.1f})  delay mean {np.mean([m(r[k], 'delay_mean') for r in R.values()]):5.2f}"
              f"  p95 {np.mean([m(r[k], 'delay_p95') for r in R.values()]):5.1f}  backlog {np.mean([m(r[k], 'backlog') for r in R.values()]):6.1f}")
    for a, b in (("adaptive", "lp"), ("student_argmax", "adaptive"), ("student_sampled", "adaptive"),
                 ("student_argmax", "lp"), ("exact_oracle", "adaptive")):
        d = [100 * (m(r[a]) - m(r[b])) / r["U_ep"] for r in R.values()]
        print(f"{a} - {b}: {ci(d)} pp, above {int((np.array(d) > 0).sum())}/{len(d)}, p={p(d):.2g}")
    for mode in ("argmax", "sampled"):
        kap = [100 * m(r[f"student_{mode}"]) / m(r["adaptive"]) for r in R.values()]
        fid = [100 * m(r[f"student_{mode}"], "fid") for r in R.values()]
        print(f"student {mode}: kappa vs adaptive {np.mean(kap):.1f} (min {np.min(kap):.1f}), F {np.mean(fid):.1f}")
    gap = [100 * (m(r["exact_oracle"]) - m(r["lp"])) / r["U_ep"] for r in R.values()]
    closed = [100 * (m(r["adaptive"]) - m(r["lp"])) / r["U_ep"] for r in R.values()]
    print(f"teacher-oracle gap {np.mean(gap):.2f} pp; adaptive closes {np.mean(closed):.2f} pp "
          f"({100 * np.mean(closed) / np.mean(gap):.0f}% of the mean gap)")
    dd = [m(r["student_argmax"], "delay_mean") - m(r["lp"], "delay_mean") for r in R.values()]
    print(f"mean delay student(argmax) - LP teacher: {ci(dd)} slots")


def tdelay():
    R = {os.path.basename(f)[:3]: json.load(open(f)) for f in sorted(glob.glob(f"{D}/tdelay/*.json"))}
    if GENIE:
        for k, r in R.items():
            r.update(json.load(open(f"{D}/tdelay_genie/{k}.json")))
    if not R:
        return
    print(f"\n== B: packet delay in S1, n={len(R)}, 10 episodes (slots)")
    for k in [f"lp_clock_P{P}" for P in (5, 10, 20, 40, 80)] + ["maxweight", "exact_oracle", "co_tdma"]:
        rho = [100 * m(r[k]) / r["U_200"] for r in R.values()]
        print(f"{k:14s} rho {np.mean(rho):6.2f}  delay mean {np.mean([m(r[k], 'delay_mean') for r in R.values()]):6.2f}"
              f"  p95 {np.mean([m(r[k], 'delay_p95') for r in R.values()]):6.1f}  backlog {np.mean([m(r[k], 'backlog') for r in R.values()]):7.1f}")


def pstud():
    rows = {}
    for f in sorted(glob.glob(f"{D}/pstud/*.json")):
        t, P = os.path.basename(f)[:-5].split("_P")
        rows.setdefault(int(P), {})[t] = json.load(open(f))
        if GENIE:
            rows[int(P)][t]["teacher"] = _gref(t, int(P))
    if not rows:
        return
    print("\n== B: imitation-only students with cycle length P (S1, seed 0, 10 episodes)")
    for P in sorted(rows):
        R = rows[P]
        for mode in ("argmax", "sampled"):
            kap = [100 * m(r[f"student_{mode}"]) / m(r["teacher"]) for r in R.values()]
            fid = [100 * m(r[f"student_{mode}"], "fid") for r in R.values()]
            rho = [100 * m(r[f"student_{mode}"]) / r["U_200"] for r in R.values()]
            d = [m(r[f"student_{mode}"], "delay_mean") for r in R.values()]
            d95 = [m(r[f"student_{mode}"], "delay_p95") for r in R.values()]
            print(f"P={P:3d} n={len(R)} {mode:7s} rho {np.mean(rho):6.2f} kappa {np.mean(kap):6.1f} (min {np.min(kap):5.1f}) "
                  f"F {np.mean(fid):5.1f} delay {np.mean(d):5.2f} p95 {np.mean(d95):5.1f}")
        tr = [100 * m(r["teacher"]) / r["U_200"] for r in R.values()]
        print(f"P={P:3d} teacher rho {np.mean(tr):6.2f} delay {np.mean([m(r['teacher'], 'delay_mean') for r in R.values()]):5.2f}"
              f" p95 {np.mean([m(r['teacher'], 'delay_p95') for r in R.values()]):5.1f}")


def rlsweep():
    """RL-alone MAPPO with PPO settings varied (configs from extension_checks.py --configs)."""
    rows = {}
    for f in sorted(glob.glob(f"{D}/rlsweep/*.json")):
        r = json.load(open(f))
        if GENIE:
            r["teacher"] = _gref(os.path.basename(f)[-8:-5], 20)
        rows.setdefault(r["config"]["name"], {})[os.path.basename(f)[-8:-5]] = r
    if not rows:
        return
    print("\n== RL alone (S1, seed 0, 10 episodes): kappa vs LP teacher, F, change of training throughput over "
          "the second half of training")
    base = rows.get("base", {})
    for name, R in sorted(rows.items(), key=lambda kv: kv[0] != "base"):
        cfg = next(iter(R.values()))["config"]
        for mode in ("argmax", "sampled"):
            kap = [100 * m(r[f"student_{mode}"]) / m(r["teacher"]) for r in R.values()]
            fid = [100 * m(r[f"student_{mode}"], "fid") for r in R.values()]
            line = f"{name:8s} {mode:7s} n={len(R)} kappa {np.mean(kap):6.1f} (min {np.min(kap):5.1f}) F {np.mean(fid):5.1f}"
            common = [t for t in R if t in base]
            if name != "base" and common:
                d = [100 * (m(R[t][f"student_{mode}"]) - m(base[t][f"student_{mode}"])) / R[t]["U_200"] for t in common]
                line += f" | vs base {np.mean(d):+.2f} pp (above {int((np.array(d) > 0).sum())}/{len(d)})"
            print(line)
        rise = []
        for r in R.values():
            c = np.asarray(r["curve"], dtype=float)
            h = len(c) // 2
            rise.append(100 * (c[-100:].mean() - c[h - 100:h].mean()) / c[h - 100:h].mean())
        print(f"{'':8s} config {cfg}; training throughput, last 100 vs 100 before the half: {np.mean(rise):+.1f}%")


if __name__ == "__main__":
    adapt()
    tdelay()
    pstud()
    rlsweep()
