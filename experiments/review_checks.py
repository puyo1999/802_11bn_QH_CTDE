"""Paper 4 checks requested by the AI review (2026-12-12), scenario S1, load 5, L00-L19.

usage:
  python experiments/review_checks.py teacher --workers 4      # no training: teacher variants and baselines
  python experiments/review_checks.py student --workers 4      # imitation-only MAPPO, seed 0, robustness eval
  python experiments/review_checks.py pair --workers 4         # imitation-only MAPPO on the pair-limited teacher
  python experiments/review_checks.py rlvar --workers 4        # RL-term configurations on L01 L03 L08 L17
  python experiments/review_checks_summary.py > experiments/review_checks_summary.txt

teacher mode (10 evaluation episodes per topology, episode length 200 and 1000):
  lp_clock with cycle length P in {5, 10, 20, 40, 80}; lp_clock (P = 20) restricted to joint choices with at most
  two transmitting APs (pair-limited, as in IEEE 802.11bn MAPC agreements); queue-aware MaxWeight (per slot the
  joint choice maximizing sum_k q_k min(q_k, r_k(u)) on the true link table); Co-TDMA; per-slot exact oracle.
  U per episode from the LP of e0_upper_bound.u_rate for the episode length.
student mode (one training seed, same configuration as experiments/run_e4_il_only.sh):
  the trained student and the LP teacher (P = 20) on 10 evaluation episodes under four clock conditions:
  nominal; drift: every AP's phase offset drawn from {-1, 0, +1} slot per episode; async: every AP's phase offset
  drawn uniformly from {0, ..., P-1} per episode; none (student only): the phase observation set to zero.
  Under drift and async the teacher's cycle is executed per AP with the same offsets.
Results: experiments/review_checks/{teacher,student}/<topo>_*.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from types import SimpleNamespace

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)

from oracle_gap import LEARNERS, LPTeacher, make_oracle_env, run_episode  # noqa: E402
from e0_upper_bound import u_rate  # noqa: E402
from src.agents.mappo import collect_teacher_data, train_mappo  # noqa: E402
from src.envs.mcs_control import MCS_CONTROL  # noqa: E402
from src.envs.topology_registry import get_registry  # noqa: E402
from src.training.baseline_policies import BaselinePolicy  # noqa: E402
from src.training.lp_scheduler import (LPScheduler, SUPPORT_EPS, _flat, clock_cycle,  # noqa: E402
                                       prospective_harsh, solve_time_sharing)

LOAD, P0 = 5.0, 20
TOPOS = [f"L{i:02d}" for i in range(20)]
OUT = os.path.join(HERE, "review_checks")


def eval_seeds(seed: int) -> list[int]:
    """The original evaluation episode first, then nine further episodes."""
    return [10_000 + seed] + [30_000 + 100 * seed + j for j in range(1, 10)]


def env_args(episode_len=200):
    return SimpleNamespace(config="configs/qh_ctde.yaml", episode_len=episode_len, fading="none", fading_rho=0.0)


def u_episode(env, episode_len):
    n_h = max(0, episode_len - env.harsh_start_step) if env.harsh_mode_enabled else 0
    u0 = u_rate(env, False, LOAD)
    return (episode_len - n_h) * u0 + n_h * (u_rate(env, True, LOAD) if n_h else u0)


class PairLimitedLP(LPScheduler):
    """lp_clock whose LP admits only joint choices with at most `max_tx` transmitting APs."""

    def __init__(self, *a, max_tx=2, **k):
        self.max_tx = max_tx
        super().__init__(*a, **k)

    def _plan(self, env, harsh):
        if harsh not in self.plans:
            combos, rates, *_ = self._tables(env, harsh)
            keep = np.flatnonzero((combos >= 0).sum(1) <= self.max_tx)
            n_real = [len(s) for s in env.topo.sta_positions]
            p_sub = solve_time_sharing(combos[keep], rates[keep], self._lam_vector(env), n_real)
            p = np.zeros(len(combos))
            p[keep] = p_sub
            support = np.flatnonzero(p > SUPPORT_EPS)
            self.plans[harsh] = (support, p[support], np.zeros(len(support)))
        return self.plans[harsh]

    def __call__(self, env):
        return self.act(env)


class MaxWeight:
    """Per slot, the joint choice maximizing sum_k q_k min(q_k, r_k(u)) on the true (mean) link table."""

    def __init__(self):
        self.lp = LPScheduler("lp_clock", LOAD)

    def reset(self):
        self.lp.reset()

    def __call__(self, env):
        harsh = prospective_harsh(env)
        combos, rates, mcs, *_ = self.lp._tables(env, harsh)
        q = env.queues()
        sta = np.where(combos >= 0, combos, 0)
        qq = q[np.arange(env.n_aps)[None, :], sta]
        w = np.where(combos >= 0, qq * np.minimum(qq, rates), 0.0).sum(1)
        row = int(np.argmax(w))
        stas = combos[row].copy()
        stas[[i for i, s in enumerate(stas) if s >= 0 and q[i, s] <= 0]] = -1
        return _flat(env, stas.tolist(), mcs[row].tolist())


class OffsetTeacher:
    """lp_clock (P0) executed per AP with phase offsets: AP i plays its entry of the cycle row at phase
    (t + offset_i) mod P. Offsets are set per episode with set_offsets()."""

    def __init__(self):
        self.lp = LPScheduler("lp_clock", LOAD, period=P0)
        self.off = None

    def set_offsets(self, off):
        self.off = np.asarray(off, dtype=int)

    def reset(self):
        self.lp.reset()

    def __call__(self, env):
        lp = self.lp
        harsh = prospective_harsh(env)
        combos, rates, mcs, *_ = lp._tables(env, harsh)
        support, p, _ = lp._plan(env, harsh)
        if harsh not in lp.cycles:
            lp.cycles[harsh] = (clock_cycle(p, P0), p.copy())
        cyc = lp.cycles[harsh][0]
        q = env.queues()
        stas, ms = [], []
        for i in range(env.n_aps):
            row = support[cyc[(lp.slot + self.off[i]) % P0]]
            s = int(combos[row, i])
            if s >= 0 and q[i, s] <= 0:
                s = -1
            stas.append(s)
            ms.append(int(mcs[row, i]))
        lp.slot += 1
        return _flat(env, stas, ms)


class PhaseObs:
    """ClockObs with per-AP phase offsets; mode 'none' sets the phase observation to zero."""

    def __init__(self, env, period):
        self.env, self.period, self.off, self.zero = env, period, None, False

    def __getattr__(self, name):
        return getattr(self.env, name)

    def _augment(self, obs):
        phase = np.zeros((obs.shape[0], self.period), dtype=np.float32)
        if not self.zero:
            off = self.off if self.off is not None else np.zeros(obs.shape[0], dtype=int)
            for i in range(obs.shape[0]):
                phase[i, (self.env._step + int(off[i])) % self.period] = 1.0
        return np.concatenate([obs, phase], axis=1)

    def reset(self, **kw):
        obs, info = self.env.reset(**kw)
        return self._augment(obs), info

    def step(self, action):
        obs, r, d, t, info = self.env.step(action)
        return self._augment(obs), r, d, t, info


def offsets(cond, n, seed):
    rng = np.random.default_rng((seed, 77))
    if cond == "drift":
        return rng.integers(-1, 2, size=n)
    if cond == "async":
        return rng.integers(0, P0, size=n)
    return np.zeros(n, dtype=int)


def teacher_job(topo_id):
    path = os.path.join(OUT, "teacher", f"{topo_id}.json")
    if os.path.exists(path):
        return path
    torch.set_num_threads(1)
    topo = get_registry("configs/topologies_random.yaml").get(topo_id)
    res = {}
    for ep_len in (200, 1000):
        env = make_oracle_env(env_args(ep_len), topo, LOAD)
        env.reset(seed=0)
        res[f"U_{ep_len}"] = u_episode(env, ep_len)
        pols = {f"lp_clock_P{P}": (lambda P=P: LPTeacher(LOAD, "lp_clock", P)) for P in (5, 10, 20, 40, 80)}
        if ep_len == 200:
            pols["lp_clock_P20_pair"] = lambda: PairLimitedLP("lp_clock", LOAD, period=20, max_tx=2)
            pols["maxweight"] = MaxWeight
            pols["co_tdma"] = None
            pols["exact_oracle"] = None
        for name, make in pols.items():
            vals = []
            for s in eval_seeds(0):
                if make is None:
                    b = BaselinePolicy(name, seed=s)
                    vals.append(run_episode(env, lambda o, b=b: b.act(env), b.observe, s)[0])
                else:
                    t = make()
                    if hasattr(t, "reset"):
                        t.reset()
                    vals.append(run_episode(env, lambda o, t=t: t(env), None, s)[0])
            res[f"{name}_{ep_len}"] = vals
    os.makedirs(os.path.dirname(path), exist_ok=True)
    json.dump(res, open(path, "w"))
    print("teacher", topo_id, flush=True)
    return path


def student_job(topo_id, seed=0):
    path = os.path.join(OUT, "student", f"{topo_id}_{seed}.json")
    if os.path.exists(path):
        return path
    torch.set_num_threads(1)
    topo = get_registry("configs/topologies_random.yaml").get(topo_id)
    args = env_args(200)
    env = make_oracle_env(args, topo, LOAD)
    genie = MCS_CONTROL["genie"]
    _, cls = LEARNERS["mappo"]
    learner = cls(env.obs_dim + P0, env.n_aps, env.k_stas, env.valid_sta_counts, n_mcs=1, seed=seed,
                  gamma=0.99, entropy_floor=0.0, teacher_coef=1.0, teacher_decay=1e9, mask_empty=False, ppo_coef=0.0)
    train_env = PhaseObs(genie(make_oracle_env(args, topo, LOAD)), P0)
    teacher = LPTeacher(LOAD, "lp_clock", P0)
    start = time.time()
    data = collect_teacher_data(train_env, teacher, 20, 1.0 / (10.0 * env.n_aps), 0.99, seed)
    learner.pretrain(data["obs"], data["actions"], data["returns"], epochs=20)
    train_mappo(train_env, learner, 1000, reward_scale=1.0 / (10.0 * env.n_aps), seed=seed, episodes_per_update=4,
                teacher=teacher)
    res = {"train_seconds": time.time() - start}
    eval_env = PhaseObs(genie(env), P0)
    for cond in ("nominal", "drift", "async", "none"):
        for mode in ("argmax", "sampled"):
            vals, fids = [], []
            for s in eval_seeds(seed):
                eval_env.off = offsets(cond, env.n_aps, s)
                eval_env.zero = cond == "none"
                torch.manual_seed(s)
                judge = OffsetTeacher()
                judge.set_offsets(eval_env.off if cond != "none" else np.zeros(env.n_aps, dtype=int))
                thp, _, fid = run_episode(eval_env, lambda o, d=(mode == "argmax"): learner.act(o, deterministic=d)[0],
                                          None, s, teacher=judge)
                vals.append(thp)
                fids.append(fid)
            res[f"student_{cond}_{mode}"] = vals
            res[f"fid_{cond}_{mode}"] = fids
        if cond != "none":
            tv = []
            for s in eval_seeds(seed):
                t = OffsetTeacher()
                t.set_offsets(offsets(cond, env.n_aps, s))
                tv.append(run_episode(env, lambda o, t=t: t(env), None, s)[0])
            res[f"teacher_{cond}"] = tv
    os.makedirs(os.path.dirname(path), exist_ok=True)
    json.dump(res, open(path, "w"))
    print("student", topo_id, f"{res['train_seconds']:.0f}s", flush=True)
    return path


RL_VARIANTS = {  # name: (ppo_coef w, teacher_decay beta)
    "rl_beta1": (1.0, 1.0),        # imitation weight decays to zero at the end of training (slower decay)
    "rl_const": (1.0, 1e9),        # constant imitation weight with the PPO term (cross-entropy anchor to the teacher)
    "rl_const_w01": (0.1, 1e9),    # constant imitation weight, PPO term scaled by 0.1
}
RL_TOPOS = ["L01", "L03", "L08", "L17"]


def variant_job(job):
    """job = (kind, topo_id, seed): kind 'pair' trains imitation-only MAPPO on the pair-limited LP teacher;
    kind in RL_VARIANTS trains MAPPO on the LP teacher (P = 20) with that RL configuration. Nominal clock,
    10 evaluation episodes, fidelity against the teacher that trained the student."""
    kind, topo_id, seed = job
    path = os.path.join(OUT, kind, f"{topo_id}_{seed}.json")
    if os.path.exists(path):
        return path
    torch.set_num_threads(1)
    topo = get_registry("configs/topologies_random.yaml").get(topo_id)
    args = env_args(200)
    env = make_oracle_env(args, topo, LOAD)
    genie = MCS_CONTROL["genie"]
    _, cls = LEARNERS["mappo"]
    ppo_coef, decay = (0.0, 1e9) if kind == "pair" else RL_VARIANTS[kind]
    make_teacher = (lambda: PairLimitedLP("lp_clock", LOAD, period=P0, max_tx=2)) if kind == "pair" \
        else (lambda: LPTeacher(LOAD, "lp_clock", P0))
    learner = cls(env.obs_dim + P0, env.n_aps, env.k_stas, env.valid_sta_counts, n_mcs=1, seed=seed,
                  gamma=0.99, entropy_floor=0.0, teacher_coef=1.0, teacher_decay=decay, mask_empty=False,
                  ppo_coef=ppo_coef)
    train_env = PhaseObs(genie(make_oracle_env(args, topo, LOAD)), P0)
    teacher = make_teacher()
    start = time.time()
    data = collect_teacher_data(train_env, teacher, 20, 1.0 / (10.0 * env.n_aps), 0.99, seed)
    learner.pretrain(data["obs"], data["actions"], data["returns"], epochs=20)
    train_mappo(train_env, learner, 1000, reward_scale=1.0 / (10.0 * env.n_aps), seed=seed, episodes_per_update=4,
                teacher=teacher)
    res = {"train_seconds": time.time() - start, "U_200": u_episode(env, 200)}
    eval_env = PhaseObs(genie(env), P0)
    for mode in ("argmax", "sampled"):
        vals, fids = [], []
        for s in eval_seeds(seed):
            torch.manual_seed(s)
            thp, _, fid = run_episode(eval_env, lambda o, d=(mode == "argmax"): learner.act(o, deterministic=d)[0],
                                      None, s, teacher=make_teacher())
            vals.append(thp)
            fids.append(fid)
        res[f"student_{mode}"] = vals
        res[f"fid_{mode}"] = fids
    tv = []
    for s in eval_seeds(seed):
        t = make_teacher()
        t.reset()
        tv.append(run_episode(env, lambda o, t=t: t(env), None, s)[0])
    res["teacher"] = tv
    os.makedirs(os.path.dirname(path), exist_ok=True)
    json.dump(res, open(path, "w"))
    print(kind, topo_id, seed, f"{res['train_seconds']:.0f}s", flush=True)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["teacher", "student", "pair", "rlvar"])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--topos", nargs="+", default=TOPOS)
    a = ap.parse_args()
    if a.mode == "pair":
        fn, jobs = variant_job, [("pair", t, 0) for t in a.topos]
    elif a.mode == "rlvar":
        fn, jobs = variant_job, [(k, t, 0) for k in RL_VARIANTS for t in RL_TOPOS]
    else:
        fn, jobs = (teacher_job if a.mode == "teacher" else student_job), a.topos
    with ProcessPoolExecutor(a.workers) as ex:
        list(ex.map(fn, jobs))


if __name__ == "__main__":
    main()
