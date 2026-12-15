"""Summary of experiments/review_checks (Paper 4 AI-review checks). Differences in pp of U, paired over topologies."""
import glob
import json
import os
import sys

import numpy as np
from scipy.stats import wilcoxon

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "review_checks")
# TEACHER=genie: teacher references under the students' GenieMCS (teacher_genie_checks.py, genie_rebase_checks.py)
GENIE = os.environ.get("TEACHER") == "genie"
TDIR = "teacher_genie" if GENIE else "teacher"


def _genie_ref(k, key):
    return json.load(open(f"{D}/teacher_genie/{k}.json"))[key]
rng = np.random.default_rng(0)


def ci(x):
    x = np.asarray(x)
    b = rng.choice(x, (10000, len(x))).mean(1)
    return f"{x.mean():+.2f} [{np.percentile(b, 2.5):+.2f}, {np.percentile(b, 97.5):+.2f}]"


def p(x):
    x = np.asarray(x)
    return wilcoxon(x).pvalue if np.any(x != 0) else 1.0


def teacher():
    T = {os.path.basename(f)[:3]: json.load(open(f)) for f in sorted(glob.glob(f"{D}/{TDIR}/*.json"))}
    print(f"== teacher, n={len(T)} topologies, 10 episodes each; rho = mean throughput / U (%)")
    for L in (200, 1000):
        for k in [f"lp_clock_P{P}" for P in (5, 10, 20, 40, 80)] + ["lp_clock_P20_pair", "maxweight", "co_tdma", "exact_oracle"]:
            key = f"{k}_{L}"
            if key not in next(iter(T.values())):
                continue
            rho = [100 * np.mean(t[key]) / t[f"U_{L}"] for t in T.values()]
            ref = [100 * np.mean(t[f"lp_clock_P20_{L}"]) / t[f"U_{L}"] for t in T.values()]
            d = np.subtract(rho, ref)
            print(f"T={L:4d} {k:20s} rho {np.mean(rho):6.2f}  min {np.min(rho):6.2f}  diff vs P20 {ci(d)} "
                  f"above {int((d > 0).sum())}/{len(d)} p={p(d):.2g}")
    cv = [np.std(t["lp_clock_P20_200"], ddof=1) / np.mean(t["lp_clock_P20_200"]) for t in T.values()]
    print(f"episode-to-episode CV of the P20 teacher: mean {100 * np.mean(cv):.2f}%, max {100 * np.max(cv):.2f}%")
    first = [100 * t["lp_clock_P20_200"][0] / t["U_200"] for t in T.values()]
    print(f"P20 rho on the first (original) episode only: {np.mean(first):.2f}")
    return T


def student(T):
    S = {os.path.basename(f)[:3]: json.load(open(f)) for f in sorted(glob.glob(f"{D}/student/*_0.json"))}
    if GENIE:
        for k, s in S.items():
            s.update(json.load(open(f"{D}/offset_genie/{k}.json")))
    if not S:
        return
    print(f"\n== student (imitation only, seed 0), n={len(S)}; kappa vs nominal teacher, kappa' vs same-offset teacher")
    for c in ("nominal", "drift", "async", "none"):
        for m in ("argmax", "sampled"):
            kap, kap2, fid, d = [], [], [], []
            for k, s in S.items():
                tn = np.mean(T[k]["lp_clock_P20_200"])
                st = np.mean(s[f"student_{c}_{m}"])
                kap.append(100 * st / tn)
                fid.append(100 * np.mean(s[f"fid_{c}_{m}"]))
                d.append(100 * (st - tn) / T[k]["U_200"])
                if c in ("drift", "async"):
                    kap2.append(100 * st / np.mean(s[f"teacher_{c}"]))
            extra = f" kappa' {np.mean(kap2):6.1f}" if kap2 else ""
            print(f"{c:8s} {m:7s} kappa {np.mean(kap):6.1f} (min {np.min(kap):5.1f}) F {np.mean(fid):5.1f} "
                  f"diff vs nominal teacher (pp U) {ci(d)} p={p(d):.2g}{extra}")
        if c in ("drift", "async"):
            tk = [100 * np.mean(s[f"teacher_{c}"]) / np.mean(T[k]["lp_clock_P20_200"]) for k, s in S.items()]
            print(f"   teacher with {c} offsets: kappa {np.mean(tk):6.1f} (min {np.min(tk):5.1f})")
    cv = [np.std(s["student_nominal_argmax"], ddof=1) / np.mean(s["student_nominal_argmax"]) for s in S.values()]
    print(f"episode-to-episode CV of the student (nominal argmax): mean {100 * np.mean(cv):.2f}%")
    first = [100 * s["student_nominal_argmax"][0] / T[k]["lp_clock_P20_200"][0] for k, s in S.items()]
    print(f"kappa on the original evaluation episode only: {np.mean(first):.2f}")


def variants():
    for kind in ["pair", "rl_beta1", "rl_const", "rl_const_w01"]:
        R = {os.path.basename(f)[:3]: json.load(open(f)) for f in sorted(glob.glob(f"{D}/{kind}/*_0.json"))}
        if GENIE:
            for k, r in R.items():
                r["teacher"] = _genie_ref(k, "lp_clock_P20_pair_200" if kind == "pair" else "lp_clock_P20_200")
        if not R:
            continue
        print(f"\n== {kind}, n={len(R)} (seed 0, 10 episodes); rho vs U, kappa vs the teacher that trained the student")
        print(f"teacher rho {np.mean([100 * np.mean(r['teacher']) / r['U_200'] for r in R.values()]):.2f}")
        for m in ("argmax", "sampled"):
            rho = [100 * np.mean(r[f"student_{m}"]) / r["U_200"] for r in R.values()]
            kap = [100 * np.mean(r[f"student_{m}"]) / np.mean(r["teacher"]) for r in R.values()]
            fid = [100 * np.mean(r[f"fid_{m}"]) for r in R.values()]
            d = [100 * (np.mean(r[f"student_{m}"]) - np.mean(r["teacher"])) / r["U_200"] for r in R.values()]
            print(f"{m:7s} rho {np.mean(rho):6.2f} kappa {np.mean(kap):6.1f} (min {np.min(kap):5.1f}) F {np.mean(fid):5.1f} "
                  f"student-teacher {ci(d)} p={p(d):.2g}")
            if kind != "pair":
                base = json.load(open(f"{D}/student/{next(iter(R))}_0.json")) if False else None
                il = [100 * np.mean(json.load(open(f"{D}/student/{k}_0.json"))[f"student_nominal_{m}"]) / r["U_200"]
                      for k, r in R.items()]
                dd = np.subtract(rho, il)
                print(f"        vs imitation only: {ci(dd)} above {int((dd > 0).sum())}/{len(dd)}")


if __name__ == "__main__":
    T = teacher()
    student(T)
    variants()
