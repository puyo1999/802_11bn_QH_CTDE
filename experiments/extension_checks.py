"""Paper 4 extension experiments (2026-12-13), load 5, L00-L19.

usage:
  python experiments/extension_checks.py adapt --workers 4     # A: channel-adaptive teacher in S3 (seed 0)
  python experiments/extension_checks.py tdelay --workers 4    # B: packet delay of teachers and references in S1
  python experiments/extension_checks.py pstud --workers 4     # B: imitation-only students for P in {10, 20, 40}
  python experiments/extension_checks.py rlsweep --configs base clip03:clip=0.3 ep2000:episodes=2000
                                                               # RL alone, PPO settings from the command line
  python experiments/extension_checks.py s3anchor              # S3: imitation alone vs constant imitation + PPO

A (S3, i.i.d. Rayleigh fading per slot, genie MCS for every policy): the adaptive teacher keeps the joint choice of
  the periodic LP cycle (P = 20, planned with the expected delivery under fading) and lets every transmitting AP
  serve, among its STAs with a nonempty queue, the STA with the largest estimated delivery min(q_k, r_k), where
  r_k uses the instantaneous gain of the AP's own link and the mean interference of the other APs of the cycle's
  joint choice. Every input is local to the AP (own queues, own-link gain, the plan). The student observes the same
  local inputs (LocalCSIObs + slot phase) and is trained by imitation alone (w = 0, constant imitation weight).
B (S1): FIFO packet delay in slots, reconstructed from arrivals and deliveries per STA; mean and 95th percentile of
  the delivered packets, plus the backlog left at the end of the episode.
Ten evaluation episodes per topology (seeds as in review_checks.eval_seeds). Results: experiments/extension_checks/.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from types import SimpleNamespace

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)

from oracle_gap import LEARNERS, LPTeacher, LocalCSIObs, make_oracle_env  # noqa: E402
from review_checks import MaxWeight, PhaseObs, eval_seeds, u_episode  # noqa: E402
from src.agents.mappo import collect_teacher_data, train_mappo  # noqa: E402
from src.envs.mcs_control import MCS_CONTROL  # noqa: E402
from src.envs.topology_registry import get_registry  # noqa: E402
from src.training.baseline_policies import BaselinePolicy  # noqa: E402
from src.training.lp_scheduler import LPScheduler, _flat, clock_cycle, combo_rates, prospective_harsh  # noqa: E402

LOAD = 5.0
TOPOS = [f"L{i:02d}" for i in range(20)]
OUT = os.path.join(HERE, "extension_checks")
U_RAYLEIGH = json.load(open(os.path.join(HERE, "e0_upper_bound_rayleigh.json")))


def env_args(fading="none"):
    return SimpleNamespace(config="configs/qh_ctde.yaml", episode_len=200, fading=fading, fading_rho=0.0)


class AdaptiveLP(LPScheduler):
    """lp_clock (ergodic plan) with per-AP opportunistic STA choice from the own-link instantaneous gain."""

    def __call__(self, env):
        return self.act(env)

    def act(self, env):
        harsh = prospective_harsh(env)
        combos, rates, mcs, signal, interference, blocks = self._tables(env, harsh)
        support, p, _ = self._plan(env, harsh)
        if harsh not in self.cycles or not np.array_equal(self.cycles[harsh][1], p):
            self.cycles[harsh] = (clock_cycle(p, self.period), p.copy())
        row = int(support[self.cycles[harsh][0][self.slot % self.period]])
        base = combos[row].copy()
        stas = base.copy()
        q = env.queues()
        gain = env.interference.fading_gain
        n_real = [len(s) for s in env.topo.sta_positions]
        for i in range(env.n_aps):
            if base[i] < 0:
                continue
            cands = [k for k in range(n_real[i]) if q[i, k] > 0]
            if not cands:
                stas[i] = -1
                continue
            if gain is None:
                stas[i] = base[i] if q[i, base[i]] > 0 else -1
                continue
            trial = np.repeat(base[None, :], len(cands), axis=0)
            trial[:, i] = cands
            fad = np.ones_like(gain)
            fad[i, i, :] = gain[i, i, :]
            r, _ = combo_rates(env, trial, signal, interference, blocks, fading=fad)
            est = np.minimum(q[i, cands], r[:, i])
            if est.max() > 0:
                stas[i] = cands[int(np.argmax(est))]
            else:
                stas[i] = base[i] if q[i, base[i]] > 0 else -1
        self.slot += 1
        return _flat(env, stas.tolist(), mcs[row].tolist())


def run_delay(env, act, seed, teacher=None):
    """Throughput, mean and 95th-percentile FIFO delay (slots) of delivered packets, backlog at the end, fidelity."""
    obs, _ = env.reset(seed=seed)
    if teacher is not None:
        teacher.reset()
    n_real = [len(s) for s in env.topo.sta_positions]
    fifo = [[deque() for _ in range(env.k_stas)] for _ in range(env.n_aps)]
    delays, total, agree, decisions, t, done = [], 0.0, 0, 0, 0, False
    while not done:
        q0 = np.asarray(env.queues(), dtype=float).copy()
        action = np.asarray(act(obs))
        if teacher is not None:
            label = np.asarray(teacher(env))
            agree += int((action[0::2] == label[0::2]).sum())
            decisions += len(label) // 2
        obs, _, done, _, info = env.step(action)
        q1 = np.asarray(env.queues(), dtype=float)
        served = np.zeros_like(q0)
        for i, thp in enumerate(info["thp"]):
            s = int(action[2 * i])
            if thp > 0 and s < n_real[i]:
                served[i, s] = float(thp)
        admitted = np.rint(q1 - q0 + served).astype(int)
        for i in range(env.n_aps):
            for k in range(n_real[i]):
                fifo[i][k].extend([t] * max(admitted[i, k], 0))
                for _ in range(int(round(served[i, k]))):
                    if fifo[i][k]:
                        delays.append(t - fifo[i][k].popleft())
        total += info["system_throughput"]
        t += 1
    d = np.asarray(delays, dtype=float)
    out = {"thp": total, "delay_mean": float(d.mean()) if len(d) else 0.0,
           "delay_p95": float(np.percentile(d, 95)) if len(d) else 0.0,
           "backlog": float(sum(len(f) for row in fifo for f in row))}
    if teacher is not None:
        out["fid"] = agree / max(decisions, 1)
    return out


def train_student(topo, fading, make_teacher, period, local_csi, seed):
    args = env_args(fading)
    env = make_oracle_env(args, topo, LOAD)
    genie = MCS_CONTROL["genie"]
    base = (lambda e: LocalCSIObs(genie(e))) if local_csi else genie
    wrap = lambda e: PhaseObs(base(e), period)
    _, cls = LEARNERS["mappo"]
    obs_dim = env.obs_dim + period + (env.k_stas if local_csi else 0)
    learner = cls(obs_dim, env.n_aps, env.k_stas, env.valid_sta_counts, n_mcs=1, seed=seed, gamma=0.99,
                  entropy_floor=0.0, teacher_coef=1.0, teacher_decay=1e9, mask_empty=False, ppo_coef=0.0)
    train_env = wrap(make_oracle_env(args, topo, LOAD))
    teacher = make_teacher()
    start = time.time()
    data = collect_teacher_data(train_env, teacher, 20, 1.0 / (10.0 * env.n_aps), 0.99, seed)
    learner.pretrain(data["obs"], data["actions"], data["returns"], epochs=20)
    train_mappo(train_env, learner, 1000, reward_scale=1.0 / (10.0 * env.n_aps), seed=seed, episodes_per_update=4,
                teacher=teacher)
    return env, wrap(env), learner, time.time() - start


def _save(path, res, tag):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".tmp", "w") as h:
        json.dump(res, h)
    os.replace(path + ".tmp", path)
    print(tag, flush=True)


def adapt_job(job):
    topo_id, seed = job
    path = os.path.join(OUT, "adapt", f"{topo_id}_{seed}.json")
    if os.path.exists(path):
        return path
    torch.set_num_threads(1)
    topo = get_registry("configs/topologies_random.yaml").get(topo_id)
    make_adapt = lambda: AdaptiveLP("lp_clock", LOAD, period=20, mcs_mode="ergodic")
    env, eval_env, learner, secs = train_student(topo, "rayleigh", make_adapt, 20, True, seed)
    benv = MCS_CONTROL["genie"](env)
    res = {"train_seconds": secs, "U_ep": U_RAYLEIGH[topo_id]["U_ep"]}
    for mode in ("argmax", "sampled"):
        rs = []
        for s in eval_seeds(seed):
            torch.manual_seed(s)
            rs.append(run_delay(eval_env, lambda o, d=(mode == "argmax"): learner.act(o, deterministic=d)[0], s,
                                teacher=make_adapt()))
        res[f"student_{mode}"] = rs
    for name, make in (("adaptive", make_adapt), ("lp", lambda: LPTeacher(LOAD, "lp_clock", 20, "ergodic"))):
        rs = []
        for s in eval_seeds(seed):
            t = make()
            t.reset()
            rs.append(run_delay(benv, lambda o, t=t: t(benv), s))
        res[name] = rs
    for name in ("exact_oracle", "co_tdma"):
        rs = []
        for s in eval_seeds(seed):
            b = BaselinePolicy(name, seed=s)
            rs.append(run_delay(benv, lambda o, b=b: b.act(benv), s))
        res[name] = rs
    _save(path, res, f"adapt {topo_id} {seed} {secs:.0f}s")
    return path


def tdelay_job(topo_id):
    path = os.path.join(OUT, "tdelay", f"{topo_id}.json")
    if os.path.exists(path):
        return path
    torch.set_num_threads(1)
    topo = get_registry("configs/topologies_random.yaml").get(topo_id)
    env = make_oracle_env(env_args(), topo, LOAD)
    env.reset(seed=0)
    res = {"U_200": u_episode(env, 200)}
    pols = {f"lp_clock_P{P}": (lambda P=P: LPTeacher(LOAD, "lp_clock", P)) for P in (5, 10, 20, 40, 80)}
    pols["maxweight"] = MaxWeight
    for name, make in pols.items():
        rs = []
        for s in eval_seeds(0):
            t = make()
            t.reset()
            rs.append(run_delay(env, lambda o, t=t: t(env), s))
        res[name] = rs
    for name in ("exact_oracle", "co_tdma"):
        rs = []
        for s in eval_seeds(0):
            b = BaselinePolicy(name, seed=s)
            rs.append(run_delay(env, lambda o, b=b: b.act(env), s))
        res[name] = rs
    _save(path, res, f"tdelay {topo_id}")
    return path


def pstud_job(job):
    topo_id, period = job
    path = os.path.join(OUT, "pstud", f"{topo_id}_P{period}.json")
    if os.path.exists(path):
        return path
    torch.set_num_threads(1)
    topo = get_registry("configs/topologies_random.yaml").get(topo_id)
    make_t = lambda: LPTeacher(LOAD, "lp_clock", period)
    env, eval_env, learner, secs = train_student(topo, "none", make_t, period, False, 0)
    res = {"train_seconds": secs, "U_200": u_episode(env, 200)}
    for mode in ("argmax", "sampled"):
        rs = []
        for s in eval_seeds(0):
            torch.manual_seed(s)
            rs.append(run_delay(eval_env, lambda o, d=(mode == "argmax"): learner.act(o, deterministic=d)[0], s,
                                teacher=make_t()))
        res[f"student_{mode}"] = rs
    rs = []
    for s in eval_seeds(0):
        t = make_t()
        t.reset()
        rs.append(run_delay(env, lambda o, t=t: t(env), s))
    res["teacher"] = rs
    _save(path, res, f"pstud {topo_id} P{period} {secs:.0f}s")
    return path


SWEEP_TOPOS = ["L01", "L03", "L08", "L17"]
# RL-alone sweep (w = 1, c0 = 0, no behavior cloning), configurable from the command line:
#   --configs NAME[:KEY=VALUE[,KEY=VALUE...]] ...
# KEY is any MAPPO keyword (clip, lr, entropy_coef, epochs, minibatches, hidden_dim, gamma, gae_lambda) or
# 'episodes' (training episodes, default 1000). Every unspecified setting keeps the value of Table II.
DEFAULT_CONFIGS = ["ep2000:episodes=2000", "base", "clip01:clip=0.1", "clip03:clip=0.3", "clip05:clip=0.5",
                   "ent005:entropy_coef=0.05", "lr1e3:lr=1e-3"]
INT_KEYS = {"episodes", "epochs", "minibatches", "hidden_dim"}


def parse_config(spec):
    """'clip03:clip=0.3,episodes=2000' -> ('clip03', {'clip': 0.3}, 2000)."""
    name, _, body = spec.partition(":")
    kw, episodes = {}, 1000
    for item in filter(None, body.split(",")):
        key, value = item.split("=")
        value = int(value) if key in INT_KEYS else float(value)
        if key == "episodes":
            episodes = value
        else:
            kw[key] = value
    return name, kw, episodes


def rlsweep_job(job):
    """S1, MAPPO trained by RL alone with the slot phase, PPO settings varied; 10 evaluation episodes."""
    (name, kw, episodes), topo_id = job
    path = os.path.join(OUT, "rlsweep", f"{name}_{topo_id}.json")
    if os.path.exists(path):
        return path
    torch.set_num_threads(1)
    topo = get_registry("configs/topologies_random.yaml").get(topo_id)
    env = make_oracle_env(env_args(), topo, LOAD)
    wrap = lambda e: PhaseObs(MCS_CONTROL["genie"](e), 20)
    _, cls = LEARNERS["mappo"]
    learner = cls(env.obs_dim + 20, env.n_aps, env.k_stas, env.valid_sta_counts, n_mcs=1, seed=0, gamma=0.99,
                  entropy_floor=0.0, teacher_coef=0.0, mask_empty=False, ppo_coef=1.0, **kw)
    train_env = wrap(make_oracle_env(env_args(), topo, LOAD))
    start = time.time()
    curve = train_mappo(train_env, learner, episodes, reward_scale=1.0 / (10.0 * env.n_aps), seed=0,
                        episodes_per_update=4, teacher=None)
    res = {"train_seconds": time.time() - start, "U_200": u_episode(env, 200), "curve": [float(c) for c in curve],
           "config": {"name": name, "episodes": episodes, **kw}}
    eval_env = wrap(env)
    make_t = lambda: LPTeacher(LOAD, "lp_clock", 20)
    for mode in ("argmax", "sampled"):
        rs = []
        for s in eval_seeds(0):
            torch.manual_seed(s)
            rs.append(run_delay(eval_env, lambda o, d=(mode == "argmax"): learner.act(o, deterministic=d)[0], s,
                                teacher=make_t()))
        res[f"student_{mode}"] = rs
    rs = []
    for s in eval_seeds(0):
        t = make_t()
        t.reset()
        rs.append(run_delay(env, lambda o, t=t: t(env), s))
    res["teacher"] = rs
    _save(path, res, f"rlsweep {name} {topo_id} {res['train_seconds']:.0f}s")
    return path


def s3anchor_job(job):
    """S3, LP teacher (ergodic plan), students with own-link gain: imitation alone vs constant imitation + PPO."""
    kind, topo_id = job
    path = os.path.join(OUT, "s3anchor", f"{kind}_{topo_id}.json")
    if os.path.exists(path):
        return path
    torch.set_num_threads(1)
    topo = get_registry("configs/topologies_random.yaml").get(topo_id)
    args = env_args("rayleigh")
    env = make_oracle_env(args, topo, LOAD)
    wrap = lambda e: PhaseObs(LocalCSIObs(MCS_CONTROL["genie"](e)), 20)
    _, cls = LEARNERS["mappo"]
    learner = cls(env.obs_dim + 20 + env.k_stas, env.n_aps, env.k_stas, env.valid_sta_counts, n_mcs=1, seed=0,
                  gamma=0.99, entropy_floor=0.0, teacher_coef=1.0, teacher_decay=1e9, mask_empty=False,
                  ppo_coef={"il": 0.0, "anchor": 1.0}[kind])
    make_t = lambda: LPTeacher(LOAD, "lp_clock", 20, "ergodic")
    train_env = wrap(make_oracle_env(args, topo, LOAD))
    teacher = make_t()
    start = time.time()
    data = collect_teacher_data(train_env, teacher, 20, 1.0 / (10.0 * env.n_aps), 0.99, 0)
    learner.pretrain(data["obs"], data["actions"], data["returns"], epochs=20)
    train_mappo(train_env, learner, 1000, reward_scale=1.0 / (10.0 * env.n_aps), seed=0, episodes_per_update=4,
                teacher=teacher)
    res = {"train_seconds": time.time() - start, "U_ep": U_RAYLEIGH[topo_id]["U_ep"]}
    eval_env = wrap(env)
    benv = MCS_CONTROL["genie"](env)
    for mode in ("argmax", "sampled"):
        rs = []
        for s in eval_seeds(0):
            torch.manual_seed(s)
            rs.append(run_delay(eval_env, lambda o, d=(mode == "argmax"): learner.act(o, deterministic=d)[0], s,
                                teacher=make_t()))
        res[f"student_{mode}"] = rs
    rs = []
    for s in eval_seeds(0):
        t = make_t()
        t.reset()
        rs.append(run_delay(benv, lambda o, t=t: t(benv), s))
    res["teacher"] = rs
    _save(path, res, f"s3anchor {kind} {topo_id} {res['train_seconds']:.0f}s")
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["adapt", "tdelay", "pstud", "rlsweep", "s3anchor"])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--topos", nargs="+", default=TOPOS)
    ap.add_argument("--periods", nargs="+", type=int, default=[10, 20, 40])
    ap.add_argument("--configs", nargs="+", default=DEFAULT_CONFIGS,
                    help="rlsweep: NAME[:KEY=VALUE,...], KEY in MAPPO keywords or episodes")
    ap.add_argument("--sweep-topos", nargs="+", default=SWEEP_TOPOS, help="topologies of rlsweep and s3anchor")
    a = ap.parse_args()
    if a.mode == "adapt":
        fn, jobs = adapt_job, [(t, 0) for t in a.topos]
    elif a.mode == "tdelay":
        fn, jobs = tdelay_job, a.topos
    elif a.mode == "pstud":
        fn, jobs = pstud_job, [(t, P) for P in a.periods for t in a.topos]
    elif a.mode == "rlsweep":
        # longest jobs first so that they do not finish last on one worker
        cfgs = sorted((parse_config(c) for c in a.configs), key=lambda c: -c[2])
        fn, jobs = rlsweep_job, [(c, t) for c in cfgs for t in a.sweep_topos]
    else:
        fn, jobs = s3anchor_job, [(k, t) for k in ("anchor", "il") for t in a.sweep_topos]
    with ProcessPoolExecutor(a.workers) as ex:
        list(ex.map(fn, jobs))


if __name__ == "__main__":
    main()
