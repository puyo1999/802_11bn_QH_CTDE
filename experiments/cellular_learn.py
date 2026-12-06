"""
experiments/cellular_learn.py
Learned schedulers of paper3 (E2-E5): training of MAPPO (0-bit, shared actor) and Central PPO (full information)
on one drop of experiments/cellular_gap.py, and evaluation over a full episode (300 warm-up + 1000 measured slots)
against the oracle and the references with the metrics of LA0/LA1.

    python experiments/cellular_learn.py pilot --drop 0 --episodes 300 --train-len 400

Training episodes are shorter than the evaluation episode and start from the PF averages of
CellularSim.initial_avg_rate, which are near their steady state; the training seeds differ from the evaluation
seed, so the learner is evaluated on fading and arrival sequences that it has not seen.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import replace

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from cellular_gap import Meter, decide, run_jobs                     # noqa: E402
from src.agents.mappo import CentralPPO, SharedCentralPPO, SharedMAPPO, SharedMAPPOX, train_mappo   # noqa: E402
from src.cellular.linkadapt import LinkAdapter                       # noqa: E402
from src.cellular.marl_env import CellularMARLEnv                    # noqa: E402
from src.cellular.sim import CellularConfig, CellularSim             # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cellular_results", "learn_jobs")
LEARNERS = {"mappo": SharedMAPPO, "central": CentralPPO, "central_shared": SharedCentralPPO}
EVAL_SEED = 0          # the evaluation seed of LA0/LA1, so that references and learners see the same sequences


def evaluate_learner(cfg: CellularConfig, drop: int, learner, cqi_mode: str, deterministic: bool,
                     obs_variant: str = "base") -> dict:
    env = CellularMARLEnv(cfg, drop, cqi_mode, obs_variant)
    obs, _ = env.reset(seed=EVAL_SEED)
    meter, done = Meter(env.sim), False
    torch.manual_seed(EVAL_SEED)
    while not done:
        measuring, arrivals = env.sim.measuring, env.sim.arrivals.copy()
        action = learner.act(obs, deterministic=deterministic)[0]
        obs, _, done, _, info = env.step(action)
        if measuring:
            meter.record(arrivals, info["targets"], info["cqis"], info["out"])
    return meter.result()


def evaluate_reference(cfg: CellularConfig, drop: int, policy: str, cqi_mode: str) -> dict:
    sim = CellularSim(cfg, drop_seed=drop)
    sim.reset(seed=EVAL_SEED)
    adapter = LinkAdapter(sim, "genie" if cqi_mode == "ideal" else "local")
    meter = Meter(sim)
    while not sim.done:
        measuring, arrivals = sim.measuring, sim.arrivals.copy()
        targets = decide(sim, policy, sim.t)[0]
        cqis = adapter.select(targets)
        out = sim.step(targets, cqis)
        adapter.update(targets, cqis, out["success"])
        if measuring:
            meter.record(arrivals, targets, cqis, out)
    return meter.result()


def learn_job(job: tuple) -> dict:
    """job = (drop, delay, speed, learner, cqi_mode, episodes, train_len, seed[, gamma[, objective[, cluster_size,
    ues]]]); saved to learn_jobs/.

    gamma is the discount of PPO (default 0.99 of the companion study); gamma = 0 makes the learner maximize the
    expected slot utility, i.e., the objective of the per-slot oracle. objective is the scheduling objective of
    the slot utility (default pf; E4 also trains with throughput). variant (E5b) is "" for the original runs,
    "v2" for the base observation with the mute share, the utility curve and the saved weights, and "cross" for
    the observation variant of marl_env with the same additions."""
    drop, delay, speed, key, cqi_mode, episodes, train_len, seed = job[:8]
    gamma = job[8] if len(job) > 8 else 0.99
    objective = job[9] if len(job) > 9 else "pf"
    cluster_size, ues = (job[10], job[11]) if len(job) > 11 else (3, 4)
    variant = job[12] if len(job) > 12 else ""
    obs_variant = "cross" if variant == "cross" else "base"
    # E5c training variants of MAPPO: (learner options, episodes per update, reward)
    e5c = {"batch8": ({}, 8, "env"), "ent": ({"entropy_decay": False, "entropy_coef": 0.05}, 1, "env"),
           "pa": ({"per_agent_ratio": True}, 1, "env"), "diff": ({"agent_rewards": True}, 1, "agents")}
    opts, per_update, reward_fn = e5c.get(variant, ({}, 1, "env"))
    name = f"d{drop}_delay{delay}_v{speed:g}_{key}_{cqi_mode}_E{episodes}_L{train_len}_s{seed}"
    if gamma != 0.99:
        name += f"_g{gamma:g}"
    if objective != "pf":
        name += f"_{objective}"
    if (cluster_size, ues) != (3, 4):
        name += f"_C{cluster_size}U{ues}"
    if variant:
        name += f"_{variant}"
    path = os.path.join(OUT, name + ".json")
    if os.path.exists(path):
        with open(path) as handle:
            return json.load(handle)
    torch.set_num_threads(1)
    cfg = CellularConfig(cluster_size=cluster_size, ues_per_cell=ues, n_subbands=4, objective=objective,
                         cqi_delay=delay, speed_kmh=speed)
    train_cfg = replace(cfg, episode_len=train_len, warmup_slots=0)
    env = CellularMARLEnv(train_cfg, drop, cqi_mode, obs_variant, agent_rewards=reward_fn == "agents")
    cls = SharedMAPPOX if variant in e5c else LEARNERS[key]
    learner = cls(env.obs_dim, env.n_aps, env.k_stas, env.valid_sta_counts, n_mcs=env.n_mcs, seed=seed,
                  gamma=gamma, **opts)
    start = time.time()
    curve = train_mappo(env, learner, episodes, reward_scale=1.0, seed=seed + 1, reward_fn=reward_fn,
                        episodes_per_update=per_update)
    train_s = time.time() - start
    result = {"job": list(job), "train_seconds": train_s, "curve": curve,
              "sampled": evaluate_learner(cfg, drop, learner, cqi_mode, False, obs_variant),
              "argmax": evaluate_learner(cfg, drop, learner, cqi_mode, True, obs_variant)}
    os.makedirs(OUT, exist_ok=True)
    if variant:
        result["utility_curve"] = learner.utility_curve
        os.makedirs(os.path.join(OUT, "models"), exist_ok=True)
        torch.save({k: m.state_dict() for k, m in vars(learner).items() if isinstance(m, torch.nn.Module)},
                   os.path.join(OUT, "models", name + ".pt"))
    with open(path + ".tmp", "w") as handle:
        json.dump(result, handle)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(path + ".tmp", path)
    return result


def learn_rows(job: tuple) -> list[dict]:
    return [learn_job(job)]


def pilot(args) -> None:
    """One drop: references and both learners with ideal CQI, relative to the oracle with genie CQI."""
    cfg = CellularConfig(cluster_size=3, ues_per_cell=4, n_subbands=4, objective="pf", cqi_delay=args.delay,
                         speed_kmh=args.speed)
    refs = {p: evaluate_reference(cfg, args.drop, p, "ideal") for p in ("oracle", "full_reuse", "greedy_muting")}
    jobs = [(args.drop, args.delay, args.speed, key, "ideal", args.episodes, args.train_len, 0, args.gamma)
            for key in args.learners]
    if args.workers > 1:
        run_jobs(learn_rows, jobs, args.workers)
    results = [learn_job(j) for j in jobs]          # read back from learn_jobs/ in job order
    base = refs["oracle"]

    def rel(r):
        return 100 * np.exp((r["log_utility"] - base["log_utility"]) / r["n_ues"])

    print(f"\n== pilot drop {args.drop}, d={args.delay}, v={args.speed:g} km/h, ideal CQI: geometric-mean rate / "
          f"oracle (%)")
    for p, r in refs.items():
        print(f"{p:>16}: {rel(r):6.1f}")
    summary = {"refs": {p: rel(r) for p, r in refs.items()}}
    for job, res in zip(jobs, results):
        curve = np.array(res["curve"])
        k = max(len(curve) // 10, 1)
        print(f"{job[3] + f' g={job[8]:g}':>16}: sampled {rel(res['sampled']):6.1f}, argmax {rel(res['argmax']):6.1f}  "
              f"(train {res['train_seconds'] / 60:.0f} min; slot throughput first/last 10%: "
              f"{curve[:k].mean() / args.train_len:.3f} / {curve[-k:].mean() / args.train_len:.3f})")
        summary[f"{job[3]}_g{job[8]:g}"] = {"sampled": rel(res["sampled"]), "argmax": rel(res["argmax"]),
                           "train_seconds": res["train_seconds"]}
    with open(os.path.join(os.path.dirname(OUT), f"learn_pilot_d{args.drop}_g{args.gamma:g}.json"), "w") as handle:
        json.dump(summary, handle, indent=2)


REFERENCES = ("oracle", "full_reuse", "greedy_muting", "causal_full_reuse", "causal_greedy")


def e2_refs(job: tuple) -> list[dict]:
    """job = (drop, delay, speed): references with genie and with local (OLLA) CQI, log utility per policy."""
    drop, delay, speed = job
    path = os.path.join(os.path.dirname(OUT), "e2_refs", f"d{drop}_delay{delay}_v{speed:g}.json")
    if os.path.exists(path):
        with open(path) as handle:
            return json.load(handle)
    cfg = CellularConfig(cluster_size=3, ues_per_cell=4, n_subbands=4, objective="pf", cqi_delay=delay,
                         speed_kmh=speed)
    rows = []
    for cqi_mode in ("ideal", "olla"):
        for p in REFERENCES:
            r = evaluate_reference(cfg, drop, p, cqi_mode)
            rows.append({"drop": drop, "policy": p, "cqi_mode": cqi_mode, "log_utility": r["log_utility"],
                         "n_ues": r["n_ues"]})
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as handle:
        json.dump(rows, handle)
    return rows


E4_REFERENCES = REFERENCES + ("cluster_tdma",)
E4_JOBS = os.path.join(os.path.dirname(OUT), "e4_refs")


def e4_refs(job: tuple) -> list[dict]:
    """job = (drop, delay, speed, objective): references with genie and with local (OLLA) CQI, all metrics."""
    drop, delay, speed, objective = job
    path = os.path.join(E4_JOBS, f"d{drop}_delay{delay}_v{speed:g}_{objective}.json")
    if os.path.exists(path):
        with open(path) as handle:
            return json.load(handle)
    cfg = CellularConfig(cluster_size=3, ues_per_cell=4, n_subbands=4, objective=objective, cqi_delay=delay,
                         speed_kmh=speed)
    rows = [{"drop": drop, "objective": objective, "policy": p, "cqi_mode": cqi_mode,
             **evaluate_reference(cfg, drop, p, cqi_mode)}
            for cqi_mode in ("ideal", "olla") for p in E4_REFERENCES]
    os.makedirs(E4_JOBS, exist_ok=True)
    with open(path + ".tmp", "w") as handle:
        json.dump(rows, handle)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(path + ".tmp", path)
    return rows


def e4_unit(job: tuple) -> list[dict]:
    if job[0] == "refs":
        return e4_refs(job[1:])
    return learn_rows(job)


def e4(args) -> None:
    """E4: the setting of E2 under the PF and the throughput objective. References on drops 0..R-1 (--ref-drops),
    MAPPO on drops 0..D-1 (--drops) with the CQI controls of --cqi-modes; the PF learners are those of E2.
    Every scheduler is reported by its throughput relative to the throughput of the oracle with genie CQI under
    the throughput objective, its geometric-mean rate relative to the oracle with genie CQI under the PF
    objective, its fifth-percentile UE rate, and its share of UEs without service."""
    objectives = ("pf", "throughput")
    ref_drops, drops = list(range(args.ref_drops)), list(range(args.drops))
    learner_jobs = [(d, args.delay, args.speed, key, mode, args.episodes, args.train_len, 0, args.gamma, obj)
                    for obj in objectives for key in args.learners for d in drops for mode in args.cqi_modes]
    jobs = learner_jobs + [("refs", d, args.delay, args.speed, obj) for obj in objectives for d in ref_drops]
    if run_jobs(e4_unit, jobs, args.workers) is None:
        return
    table = []
    for obj in objectives:
        for d in ref_drops:
            table += e4_refs((d, args.delay, args.speed, obj))
    for j in learner_jobs:
        res = learn_job(j)
        for how in ("sampled", "argmax"):
            table.append({"drop": j[0], "objective": j[9], "policy": f"{j[3]}|{how}", "cqi_mode": j[4], **res[how]})
    base_thr = {r["drop"]: r["throughput"] for r in table
                if r["objective"] == "throughput" and r["policy"] == "oracle" and r["cqi_mode"] == "ideal"}
    base_pf = {r["drop"]: r["log_utility"] for r in table
               if r["objective"] == "pf" and r["policy"] == "oracle" and r["cqi_mode"] == "ideal"}
    for r in table:
        r["thr_rel"] = 100 * r["throughput"] / base_thr[r["drop"]]
        r["geo_rel"] = float(100 * np.exp((r["log_utility"] - base_pf[r["drop"]]) / r["n_ues"]))
    print(f"\n== E4: d={args.delay}, v={args.speed:g} km/h; references on {len(ref_drops)} drops, learners on "
          f"{len(drops)} drops; means over drops")
    print(f"{'objective':>10} {'scheduler':>22} {'cqi':>5} {'n':>3} {'thr/thr-orc':>11} {'geo/PF-orc':>10} "
          f"{'p5 rate':>8} {'zero share':>10}")
    keys = sorted({(r["objective"], r["policy"], r["cqi_mode"]) for r in table})
    summary = {}
    for key in keys:
        sel = [r for r in table if (r["objective"], r["policy"], r["cqi_mode"]) == key]
        # learners cached before the zero-rate metric existed (E2) have no zero_rate_share
        m = {k: float(np.nanmean([r.get(k, np.nan) for r in sel])) for k in ("thr_rel", "geo_rel", "p5_rate", "zero_rate_share")}
        m["n"] = len(sel)
        summary["|".join(key)] = {**m, "per_drop": {str(r["drop"]): {k: r[k] for k in
                                  ("thr_rel", "geo_rel", "p5_rate", "zero_rate_share", "throughput") if k in r} for r in sel}}
        print(f"{key[0]:>10} {key[1]:>22} {key[2]:>5} {len(sel):>3} {m['thr_rel']:>10.1f}% {m['geo_rel']:>9.1f}% "
              f"{m['p5_rate']:>8.4f} {100 * m['zero_rate_share']:>9.1f}%")
    name = f"e4_R{len(ref_drops)}_D{len(drops)}_delay{args.delay}_v{args.speed:g}_E{args.episodes}_g{args.gamma:g}.json"
    with open(os.path.join(os.path.dirname(OUT), name), "w") as handle:
        json.dump({"args": vars(args), "summary": summary}, handle, indent=2)


E5_CONFIGS = [(3, 2), (3, 4), (7, 2), (7, 4)]          # (cluster size C, UEs per cell U)
E5_JOBS = os.path.join(os.path.dirname(OUT), "e5_refs")


def e5_refs(job: tuple) -> list[dict]:
    """job = (drop, delay, speed, cluster_size, ues): references with ideal CQI control (genie CQI), all metrics."""
    drop, delay, speed, c, u = job
    path = os.path.join(E5_JOBS, f"d{drop}_delay{delay}_v{speed:g}_C{c}U{u}.json")
    if os.path.exists(path):
        with open(path) as handle:
            return json.load(handle)
    cfg = CellularConfig(cluster_size=c, ues_per_cell=u, n_subbands=4, objective="pf", cqi_delay=delay,
                         speed_kmh=speed)
    rows = []
    for p in REFERENCES:
        start = time.time()
        rows.append({"drop": drop, "C": c, "U": u, "policy": p, "seconds": time.time() - start,
                     **evaluate_reference(cfg, drop, p, "ideal")})
        rows[-1]["seconds"] = time.time() - start
    os.makedirs(E5_JOBS, exist_ok=True)
    with open(path + ".tmp", "w") as handle:
        json.dump(rows, handle)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(path + ".tmp", path)
    return rows


def e5_unit(job: tuple) -> list[dict]:
    if job[0] == "refs":
        return e5_refs(job[1:])
    return learn_rows(job)


def e5(args) -> None:
    """E5: cluster size. For C in {3, 7} and U in {2, 4} with ideal CQI control, the references on drops 0..D-1
    (--drops), MAPPO on the same drops, and Central PPO (--central-episodes) on drops 0..K-1 (--central-drops)
    of the configurations with C = 7. Central PPO jobs run first, because they are the longest."""
    drops = list(range(args.drops))
    central = [(d, args.delay, args.speed, "central_shared", "ideal", args.central_episodes, args.train_len, 0,
                args.gamma, "pf", c, u) for c, u in E5_CONFIGS if c == 7 for d in range(args.central_drops)]
    mappo = [(d, args.delay, args.speed, "mappo", "ideal", args.episodes, args.train_len, 0, args.gamma, "pf", c, u)
             for c, u in E5_CONFIGS for d in drops]
    refs = [("refs", d, args.delay, args.speed, c, u) for c, u in E5_CONFIGS for d in drops]
    if run_jobs(e5_unit, central + mappo + refs, args.workers, args.hours) is None:
        return
    summary = {}
    print(f"\n== E5: d={args.delay}, v={args.speed:g} km/h, ideal CQI: geometric-mean rate / oracle (%), "
          f"mean over drops")
    for c, u in E5_CONFIGS:
        rows = [r for d in drops for r in e5_refs((d, args.delay, args.speed, c, u))]
        oracle = {r["drop"]: r["log_utility"] for r in rows if r["policy"] == "oracle"}
        rel = lambda d, r: float(100 * np.exp((r["log_utility"] - oracle[d]) / r["n_ues"]))
        table = {}
        for r in rows:
            table.setdefault(r["policy"], {})[r["drop"]] = rel(r["drop"], r)
        for j in mappo + central:
            if (j[10], j[11]) == (c, u):
                res = learn_job(j)
                for how in ("sampled", "argmax"):
                    table.setdefault(f"{j[3]}|{how}", {})[j[0]] = rel(j[0], res[how])
                table.setdefault(f"{j[3]}|train_minutes", {})[j[0]] = res["train_seconds"] / 60
        oracle_s = [r["seconds"] for r in rows if r["policy"] == "oracle"]
        summary[f"C{c}U{u}"] = {"table": {k: {str(d): v for d, v in t.items()} for k, t in table.items()},
                                "oracle_minutes_per_episode": float(np.mean(oracle_s)) / 60}
        print(f"-- C = {c}, U = {u} (oracle {np.mean(oracle_s) / 60:.1f} min per evaluation episode)")
        for k, t in table.items():
            x = np.array(list(t.values()))
            print(f"{k:>30}: {x.mean():7.1f}  [" + " ".join(f"{y:5.1f}" for y in x) + "]")
    name = f"e5_D{args.drops}_K{args.central_drops}_delay{args.delay}_v{args.speed:g}_E{args.episodes}_g{args.gamma:g}.json"
    with open(os.path.join(os.path.dirname(OUT), name), "w") as handle:
        json.dump({"args": vars(args), "summary": summary}, handle, indent=2)


E5B_JOBS = os.path.join(os.path.dirname(OUT), "e5b_refs")
E5B_REFS = ("full_reuse", "greedy_muting", "causal_full_reuse", "causal_greedy")


def e5b_refs(job: tuple) -> list[dict]:
    """job = (drop, delay, speed, cluster_size, ues, policy): one reference with ideal CQI control and the mute share."""
    drop, delay, speed, c, u, policy = job
    path = os.path.join(E5B_JOBS, f"d{drop}_delay{delay}_v{speed:g}_C{c}U{u}_{policy}.json")
    if os.path.exists(path):
        with open(path) as handle:
            return json.load(handle)
    cfg = CellularConfig(cluster_size=c, ues_per_cell=u, n_subbands=4, objective="pf", cqi_delay=delay,
                         speed_kmh=speed)
    start = time.time()
    rows = [{"drop": drop, "C": c, "U": u, "policy": policy, **evaluate_reference(cfg, drop, policy, "ideal")}]
    rows[0]["seconds"] = time.time() - start
    os.makedirs(E5B_JOBS, exist_ok=True)
    with open(path + ".tmp", "w") as handle:
        json.dump(rows, handle)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(path + ".tmp", path)
    return rows


def e5b_unit(job: tuple) -> list[dict]:
    if job[0] == "refs":
        return e5b_refs(job[1:])
    return learn_rows(job)


def e5b_jobs(args) -> tuple[list, list, list, list]:
    mk = lambda d, e, c, u, v: (d, args.delay, args.speed, "mappo", "ideal", e, args.train_len, 0, args.gamma, "pf",
                                c, u, v)
    long = [mk(d, args.long_episodes, 7, u, "v2") for u in (2, 4) for d in range(args.long_drops)]
    cross = [mk(d, args.episodes, c, u, "cross") for c, u in ((7, 2), (7, 4), (3, 4)) for d in range(args.drops)]
    rerun = [mk(d, args.episodes, 7, u, "v2") for u in (2, 4) for d in range(args.long_drops)]
    refs = [("refs", d, args.delay, args.speed, 7, u, p) for u in (2, 4) for d in range(args.drops) for p in E5B_REFS]
    refs += [("refs", d, args.delay, args.speed, 7, 2, "oracle") for d in range(args.drops)]
    refs += [("refs", d, args.delay, args.speed, 7, 4, "oracle") for d in range(args.oracle_drops)]
    return long, cross, rerun, refs


def e5b(args) -> None:
    """E5b: why MAPPO stays at full reuse for C = 7. (1) training budget: MAPPO with --long-episodes on drops
    0..--long-drops-1; (2) observation: MAPPO with the cross-cell observation on drops 0..--drops-1 for C = 7 and,
    as a control, for C = 3, U = 4; (0) the mute share of the references (oracle on --oracle-drops drops for U = 4)
    and of MAPPO with the original observation and budget, retrained with the same seeds (which also checks that
    the retraining reproduces E5). All with ideal CQI control. The geometric-mean rates are relative to the oracle
    of E5 (e5_refs/)."""
    long, cross, rerun, refs = e5b_jobs(args)
    if run_jobs(e5b_unit, long + cross + rerun + refs, args.workers, args.hours) is None:
        return
    summary = {}
    for c, u in ((7, 2), (7, 4), (3, 4)):
        oracle = {d: r["log_utility"] for d in range(args.drops)
                  for r in e5_refs((d, args.delay, args.speed, c, u)) if r["policy"] == "oracle"}
        rel = lambda d, r: float(100 * np.exp((r["log_utility"] - oracle[d]) / r["n_ues"]))
        table = {}
        for j in refs:
            if (j[4], j[5]) == (c, u):
                r = e5b_refs(j[1:])[0]
                table.setdefault(r["policy"], {})[j[1]] = {"geo_rel": rel(j[1], r), "mute_share": r["mute_share"]}
        for tag, jobs in (("long", long), ("cross", cross), ("rerun", rerun)):
            for j in jobs:
                if (j[10], j[11]) == (c, u):
                    res = learn_job(j)
                    for how in ("sampled", "argmax"):
                        table.setdefault(f"mappo_{tag}|{how}", {})[j[0]] = {
                            "geo_rel": rel(j[0], res[how]), "mute_share": res[how]["mute_share"]}
        summary[f"C{c}U{u}"] = {k: {str(d): v for d, v in t.items()} for k, t in table.items()}
        print(f"-- C = {c}, U = {u}: geometric-mean rate / E5 oracle (%), mute share (%); mean over drops")
        for k, t in table.items():
            g = np.mean([v["geo_rel"] for v in t.values()])
            m = 100 * np.mean([v["mute_share"] for v in t.values()])
            print(f"{k:>24} (n={len(t):2d}): {g:6.1f}  mute {m:5.1f}")
    name = f"e5b_D{args.drops}_L{args.long_drops}_E{args.long_episodes}_delay{args.delay}_v{args.speed:g}.json"
    with open(os.path.join(os.path.dirname(OUT), name), "w") as handle:
        json.dump({"args": vars(args), "summary": summary}, handle, indent=2)


E5C_VARIANTS = ("batch8", "ent", "pa", "diff")


def e5c(args) -> None:
    """E5c: training variants of MAPPO for C = 7 (SharedMAPPOX): eight episodes per update (batch8), a constant
    entropy coefficient of 0.05 (ent), the per-agent PPO ratio (pa), and the per-agent ratio with the difference
    reward and a per-agent critic (diff), each with --long-episodes episodes on drops 0..--drops-1. Compared with
    the long run of E5b (same episodes, drops and seeds) and with causal greedy muting."""
    jobs = [(d, args.delay, args.speed, "mappo", "ideal", args.long_episodes, args.train_len, 0, args.gamma, "pf",
             7, u, v) for v in E5C_VARIANTS for u in (2, 4) for d in range(args.drops)]
    if run_jobs(e5b_unit, jobs, args.workers, args.hours) is None:
        return
    summary = {}
    for u in (2, 4):
        oracle = {d: r["log_utility"] for d in range(args.drops)
                  for r in e5_refs((d, args.delay, args.speed, 7, u)) if r["policy"] == "oracle"}
        rel = lambda d, r: float(100 * np.exp((r["log_utility"] - oracle[d]) / r["n_ues"]))
        table = {}
        for j in jobs:
            if j[11] == u:
                res = learn_job(j)
                for how in ("sampled", "argmax"):
                    table.setdefault(f"{j[12]}|{how}", {})[str(j[0])] = {
                        "geo_rel": rel(j[0], res[how]), "mute_share": res[how]["mute_share"]}
        summary[f"C7U{u}"] = table
        print(f"-- C = 7, U = {u}: geometric-mean rate / E5 oracle (%), mute share (%); mean over drops")
        for k, t in table.items():
            print(f"{k:>16}: {np.mean([v['geo_rel'] for v in t.values()]):6.1f}  "
                  f"mute {100 * np.mean([v['mute_share'] for v in t.values()]):5.1f}")
    name = f"e5c_D{args.drops}_E{args.long_episodes}_delay{args.delay}_v{args.speed:g}.json"
    with open(os.path.join(os.path.dirname(OUT), name), "w") as handle:
        json.dump({"args": vars(args), "summary": summary}, handle, indent=2)


def e3_unit(job: tuple) -> list[dict]:
    """A reference job ("refs", drop, delay, speed) or a learner job of learn_job, for one process pool."""
    if job[0] == "refs":
        return e2_refs(job[1:])
    return learn_rows(job)


E3_CONDITIONS = [(d, v) for d in (0, 4, 8) for v in (3.0, 30.0, 60.0)]


def e3(args) -> None:
    """E3 (reduced): E2 for every CQI delay and UE speed of LA0 on drops 0..D-1; one E2 summary per condition."""
    drops = list(range(args.drops))
    jobs = [("refs", d, delay, speed) for delay, speed in E3_CONDITIONS for d in drops]
    # learner jobs first by cost: the pool then ends with short jobs
    jobs = [(d, delay, speed, key, mode, args.episodes, args.train_len, 0, args.gamma)
            for key in args.learners for delay, speed in E3_CONDITIONS for d in drops for mode in args.cqi_modes] + jobs
    run_jobs(e3_unit, jobs, args.workers)
    for delay, speed in E3_CONDITIONS:
        sub = argparse.Namespace(**{**vars(args), "delay": delay, "speed": speed, "workers": 1})
        e2(sub)


def e2(args) -> None:
    """Reduced E2: learners on drops 0..D-1 with ideal, OLLA and learned CQI, against the oracle with genie CQI
    and the references (current-channel and causal) with genie and OLLA CQI. The learned-CQI learner is compared
    with the references under OLLA, which also choose the CQI from the delayed reports."""
    drops = list(range(args.drops))
    jobs = [(d, args.delay, args.speed, key, mode, args.episodes, args.train_len, 0, args.gamma)
            for d in drops for key in args.learners for mode in args.cqi_modes]
    if args.workers > 1:
        run_jobs(learn_rows, jobs, args.workers)
    results = {j: learn_job(j) for j in jobs}
    refs = [row for d in drops for row in e2_refs((d, args.delay, args.speed))]
    oracle = {r["drop"]: r["log_utility"] for r in refs if r["policy"] == "oracle" and r["cqi_mode"] == "ideal"}

    def rel(d, r):
        return float(100 * np.exp((r["log_utility"] - oracle[d]) / r["n_ues"]))

    table = {}
    for r in refs:
        table.setdefault(f"{r['policy']}|{r['cqi_mode']}", {})[r["drop"]] = rel(r["drop"], r)
    for j, res in results.items():
        for how in ("sampled", "argmax"):
            table.setdefault(f"{j[3]}|{j[4]}|{how}", {})[j[0]] = rel(j[0], res[how])
    print(f"\n== E2 (reduced): {len(drops)} drops, d={args.delay}, v={args.speed:g} km/h, {args.episodes} episodes, "
          f"gamma={args.gamma:g}: geometric-mean rate / oracle with genie CQI (%), mean and per drop")
    for k, v in table.items():
        x = np.array([v[d] for d in drops])
        print(f"{k:>34}: {x.mean():6.1f}  [" + " ".join(f"{y:5.1f}" for y in x) + "]")
    name = f"e2_D{len(drops)}_delay{args.delay}_v{args.speed:g}_E{args.episodes}_g{args.gamma:g}.json"
    with open(os.path.join(os.path.dirname(OUT), name), "w") as handle:
        json.dump({"args": vars(args), "table": table,
                   "train_seconds": {"|".join(map(str, j)): r["train_seconds"] for j, r in results.items()}},
                  handle, indent=2)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("exp", choices=["pilot", "e2", "e3", "e4", "e5", "e5b", "e5c"])
    parser.add_argument("--drop", type=int, default=0)
    parser.add_argument("--delay", type=int, default=4)
    parser.add_argument("--speed", type=float, default=3.0)
    parser.add_argument("--episodes", type=int, default=300)
    parser.add_argument("--train-len", type=int, default=400)
    parser.add_argument("--learners", nargs="+", default=["mappo", "central"])
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--drops", type=int, default=5)
    parser.add_argument("--ref-drops", type=int, default=20, help="e4: drops of the references")
    parser.add_argument("--central-drops", type=int, default=2, help="e5: drops of Central PPO with C = 7")
    parser.add_argument("--central-episodes", type=int, default=600, help="e5: training episodes of Central PPO")
    parser.add_argument("--hours", type=float, default=None, help="e5: time budget; the run resumes from its files")
    parser.add_argument("--long-episodes", type=int, default=1000, help="e5b: training episodes of the long run")
    parser.add_argument("--long-drops", type=int, default=5, help="e5b: drops of the long run and the rerun")
    parser.add_argument("--oracle-drops", type=int, default=3, help="e5b: drops of the oracle mute share, U = 4")
    parser.add_argument("--cqi-modes", nargs="+", default=["ideal", "olla", "learned"])
    args = parser.parse_args()
    {"pilot": pilot, "e2": e2, "e3": e3, "e4": e4, "e5": e5, "e5b": e5b, "e5c": e5c}[args.exp](args)


if __name__ == "__main__":
    main()
