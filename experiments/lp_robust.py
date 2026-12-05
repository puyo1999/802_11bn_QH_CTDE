"""
experiments/lp_robust.py
Robustness of the LP time-sharing scheduler (src/training/lp_scheduler.py) to model mismatch, stage R1:
no learner is trained here. Every row is normalized later by the exact per-slot oracle of the same
environment, arrivals and channel draws, so the numbers can be set against the stored learner results
(oracle_gap_results_envv2_full, _fading, staleness_results, oracle_gap_results_random_stage2).

Axes (one job = axis x topology x load x seed; finished jobs are cached in <out>/jobs/):
  meas     : log-normal error sigma in {0, 1, 2, 4, 6} dB on every planned signal / interference power.
             LP with planned (open-loop) MCS, with a back-off margin of sigma dB, with ARF, and with
             closed-loop MCS offsets per joint choice (olla).
  fading   : Rayleigh block fading per slot, and Gauss-Markov fading with rho = 0.996 (1 m/s at 6 GHz).
             The LP plans on the mean channel: planned MCS, outage-optimal MCS, ARF, closed-loop offsets
             (olla), and instantaneous
             CSI that is 0, 1, 5 or 20 slots old (0 is a genie, like the exact oracle).
  traffic  : LP rate lambda misspecified by -50 .. +100 %; square-wave load (x1.6 / x0.4, period 100 slots)
             and heterogeneous per-STA rates (x U(0.25, 1.75)), each with the nominal lambda and with an
             online EWMA estimate that re-solves the LP every 20 slots.
  mobility : every STA displaced by 1, 3 or 5 m (draws as in experiments/staleness_eval.py). The LP keeps
             the plan of the old positions (planned MCS, ARF or olla) or re-plans on the new ones.

    python experiments/lp_robust.py --axes meas fading traffic mobility
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from argparse import Namespace
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from oracle_gap import make_oracle_env  # noqa: E402
from staleness_eval import displace  # noqa: E402
from src.envs.mcs_control import ARFMCS  # noqa: E402
from src.envs.topology_registry import get_registry  # noqa: E402
from src.training.baseline_policies import BaselinePolicy  # noqa: E402
from src.training.lp_scheduler import LPScheduler  # noqa: E402

REF_FILE, RANDOM_FILE = "configs/topologies.yaml", "configs/topologies_random.yaml"
SIGMAS = [0.0, 1.0, 2.0, 4.0, 6.0]
LAM_ERRORS = [-0.5, -0.25, 0.25, 1.0]
SHIFTS = [1.0, 3.0, 5.0]


class HeteroTraffic:
    """Per-STA Poisson rates lam * w[ap, sta]. The env draws arrivals AP by AP in a full loop (step and peek),
    so a counter modulo n_aps tracks which AP is asked."""

    def __init__(self, base, weights: np.ndarray):
        self.base, self.w, self.i = base, weights, 0
        self.cfg = base.cfg

    def set_rng(self, rng):
        self.base.set_rng(rng)

    def initial_queue(self, k, qmax):
        return self.base.initial_queue(k, qmax)

    def arrivals(self, k):
        lam = self.cfg.effective_lambda * self.w[self.i % len(self.w)]
        self.i += 1
        return self.base._rng.poisson(lam, size=k).astype(np.float32)

    def step_queue(self, queue, qmax, mask=None):
        a = self.arrivals(len(queue))
        if mask is not None:
            a = a * mask
        return np.clip(queue + a, 0.0, qmax)


def episode(env, policy_act, observe, seed, step_env=None, hook=None) -> float:
    step_env = step_env or env
    obs, _ = step_env.reset(seed=seed)
    if isinstance(env.traffic, HeteroTraffic):
        env.traffic.i = 0
    total, done, t = 0.0, False, 0
    while not done:
        if hook:
            hook(env, t)
        obs, _, done, _, info = step_env.step(policy_act())
        if observe:
            observe(info)
        total += info["system_throughput"]
        t += 1
    return total


def baselines(env, seed, hook=None) -> dict:
    out = {}
    for name in ("exact_oracle", "co_tdma"):
        pol = BaselinePolicy(name, seed=seed)
        out[name] = episode(env, lambda p=pol: p.act(env), pol.observe, seed, hook=hook)
    return out


def lp(env, seed, lam, hook=None, arf=False, **kw) -> float:
    pol = LPScheduler("lp_mw", lam, **kw)
    step_env = ARFMCS(env) if arf else None
    return episode(env, lambda: pol.act(env), pol.observe, seed, step_env=step_env, hook=hook)


def make_env(topo, load, fading="none", rho=0.0):
    args = Namespace(config="configs/qh_ctde.yaml", episode_len=200, fading=fading, fading_rho=rho)
    env = make_oracle_env(args, topo, load)
    if fading == "gauss_markov":
        env.fading_rho = rho
    return env


def run_job(job):
    axis, topo_file, topo_id, load, seed, out = job
    path = os.path.join(out, "jobs", "_".join(map(str, (axis, topo_id, load, seed))) + ".json")
    if os.path.exists(path):
        return json.load(open(path))["rows"]
    topo = get_registry(topo_file).get(topo_id)
    eval_seed = 10_000 + seed
    rows = []

    def add(cond, base, values):
        for pol, thp in values.items():
            rows.append({"axis": axis, "cond": cond, "topology": topo_id, "load": load, "seed": seed,
                         "policy": pol, "throughput": thp, "exact_oracle": base["exact_oracle"],
                         "co_tdma": base["co_tdma"]})

    if axis == "meas":
        env = make_env(topo, load)
        base = baselines(env, eval_seed)
        for s in SIGMAS:
            kw = dict(sigma_db=s, meas_seed=seed)
            add(f"sigma={s:g}", base, {
                "lp_plan": lp(env, eval_seed, load, **kw),
                "lp_margin": lp(env, eval_seed, load, margin_db=s, **kw),
                "lp_arf": lp(env, eval_seed, load, arf=True, **kw),
                "lp_olla": lp(env, eval_seed, load, mcs_mode="olla", **kw)})
    elif axis == "fading":
        for name, model, rho in (("rayleigh", "rayleigh", 0.0), ("gm0.996", "gauss_markov", 0.996)):
            env = make_env(topo, load, model, rho)
            base = baselines(env, eval_seed)
            vals = {"lp_plan": lp(env, eval_seed, load, meas_seed=seed),
                    "lp_outage": lp(env, eval_seed, load, mcs_mode="outage", meas_seed=seed),
                    "lp_arf": lp(env, eval_seed, load, arf=True, meas_seed=seed),
                    "lp_olla": lp(env, eval_seed, load, mcs_mode="olla", meas_seed=seed)}
            for d in ((0, 1) if model == "rayleigh" else (0, 1, 5, 20)):
                vals[f"lp_csi{d}"] = lp(env, eval_seed, load, mcs_mode="csi", csi_delay=d, meas_seed=seed)
            add(name, base, vals)
    elif axis == "traffic":
        env = make_env(topo, load)
        base = baselines(env, eval_seed)
        add("lam_err=0", base, {"lp_plan": lp(env, eval_seed, load)})
        for e in LAM_ERRORS:
            add(f"lam_err={e:+g}", base, {"lp_plan": lp(env, eval_seed, load * (1 + e)),
                                          "lp_ewma": lp(env, eval_seed, load * (1 + e), lam_mode="ewma")})

        def square(e, t):
            lam = load * (1.6 if (t // 50) % 2 == 0 else 0.4)
            e.traffic.cfg.poisson_lambda_min = e.traffic.cfg.poisson_lambda_max = lam
        env = make_env(topo, load)
        base = baselines(env, eval_seed, hook=square)
        add("onoff", base, {"lp_plan": lp(env, eval_seed, load, hook=square),
                            "lp_ewma": lp(env, eval_seed, load, hook=square, lam_mode="ewma")})
        env = make_env(topo, load)
        w = np.random.default_rng((seed, 17)).uniform(0.25, 1.75, size=(env.n_aps,))
        env.traffic = HeteroTraffic(env.traffic, w)
        base = baselines(env, eval_seed)
        add("hetero", base, {"lp_plan": lp(env, eval_seed, load),
                             "lp_ewma": lp(env, eval_seed, load, lam_mode="ewma")})
    elif axis == "mobility":
        plan_env = make_env(topo, load)
        plan_env.reset(seed=0)
        draws = 5 if topo_file == REF_FILE else 2
        for shift in SHIFTS:
            for draw in range(draws):
                moved = displace(topo, shift, np.random.default_rng((seed, draw, int(round(100 * shift)))))
                env = make_env(moved, load)
                s = 10_000 + 100 * seed + draw
                base = baselines(env, s)
                add(f"shift={shift:g}/draw={draw}", base, {
                    "lp_stale": lp(env, s, load, plan_env=plan_env),
                    "lp_stale_arf": lp(env, s, load, plan_env=plan_env, arf=True),
                    "lp_stale_olla": lp(env, s, load, plan_env=plan_env, mcs_mode="olla"),
                    "lp_fresh": lp(env, s, load)})
    os.makedirs(os.path.dirname(path), exist_ok=True)
    json.dump({"rows": rows}, open(path + ".tmp", "w"))
    os.replace(path + ".tmp", path)
    print(f"[{axis} {topo_id} {load} {seed}] {len(rows)} rows", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--axes", nargs="+", default=["meas", "fading", "traffic", "mobility"])
    ap.add_argument("--loads", nargs="+", type=float, default=[5.0, 8.0])
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--ref-topos", nargs="+", default=["T1", "T3", "T4", "T5", "T6"])
    ap.add_argument("--random-topos", nargs="+", default=[f"L{i:02d}" for i in range(20)])
    ap.add_argument("--out", default="experiments/lp_robust_results")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    args = ap.parse_args()
    jobs = []
    for axis in args.axes:
        if axis == "mobility":   # staleness_eval setting (T3, T4, T6 at lambda = 8) plus the random topologies
            jobs += [(axis, REF_FILE, t, 8.0, s, args.out) for t in ("T3", "T4", "T6") for s in range(args.seeds)]
            jobs += [(axis, RANDOM_FILE, t, 8.0, 0, args.out) for t in args.random_topos]
            continue
        for load in args.loads:
            for s in range(args.seeds):
                jobs += [(axis, REF_FILE, t, load, s, args.out) for t in args.ref_topos]
                jobs += [(axis, RANDOM_FILE, t, load, s, args.out) for t in args.random_topos]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = [r for rs in pool.map(run_job, jobs) for r in rs]
    with open(os.path.join(args.out, "lp_robust.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
