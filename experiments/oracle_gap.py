"""
experiments/oracle_gap.py
Oracle gap on env v2 (qh_v2): every baseline and learner as a share of the exact per-slot oracle.

Baselines come from src/training/baseline_policies.py (random, greedy/round_robin with ARF,
the all-transmit SINR heuristic "oracle", co_tdma, exact_oracle). Learners are 0-bit MAPPO
(local actors) and, optionally, CentralPPO (∞-bit, autoregressive joint actor). The env runs
with allow_mute=True so learners can stay silent, and with a fixed Poisson rate per STA
(poisson_lambda_min = poisson_lambda_max = load) instead of traffic_load_ratio.

    python experiments/oracle_gap.py                       # default sweep
    python experiments/oracle_gap.py --learners mappo central --loads 5.0 --topos T3 T6
    python experiments/oracle_gap.py --mcs arf genie        # learners pick STA/mute only; MCS by ARF / genie
    python experiments/oracle_gap.py --quick               # smoke run

Diagnostics and oracle-teacher distillation for the optimization gap (use a separate --out per setting,
because finished jobs are cached by name):

    python experiments/oracle_gap.py --causal-oracle ...                 # adds the causal oracle baseline
    python experiments/oracle_gap.py --gamma 0.5 --entropy-floor 0.2 ... # PPO diagnostics
    python experiments/oracle_gap.py --bc-episodes 50 --teacher-coef 1.0 --teacher-decay 0.5 ...
    python experiments/oracle_gap.py --topology-file configs/topologies_random.yaml --topos group:stage1
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.agents.mappo import MAPPO, CentralPPO, ClockObs, MessageMAPPO, collect_teacher_data, train_mappo
from src.config import load_config
from src.config.schema import ExperimentConfig
from src.envs.env_factory import make_env
from src.envs.mcs_control import MCS_CONTROL
from src.envs.topology_registry import get_registry
from src.training.baseline_policies import BaselinePolicy
from src.training.oracle_policy import exact_oracle_actions
from src.training.lp_scheduler import LPScheduler

BASELINES = ["random", "greedy", "round_robin", "oracle", "co_tdma", "exact_oracle"]
LEARNERS = {"mappo": ("MAPPO (0-bit)", MAPPO), "central": ("CentralPPO (∞-bit)", CentralPPO),
            "mappo_msg": ("MAPPO + messages (b-bit)", MessageMAPPO)}
REFERENCE = "exact_oracle"
LABELS = {
    "random": "Random", "greedy": "Greedy (ARF)", "round_robin": "Round-robin (ARF)",
    "oracle": "All-transmit SINR heuristic", "co_tdma": "Co-TDMA", "exact_oracle": "Exact oracle",
    "causal_oracle": "Causal oracle", "lp_mw": "LP time-sharing teacher (lp_mw)",
    "lp_clock20": "LP periodic teacher (lp_clock, P=20)", "lp_clock10": "LP periodic teacher (lp_clock, P=10)",
}
MCS_LABELS = {"learned": "", "arf": " + ARF MCS", "genie": " + genie MCS"}


def label(policy: str) -> str:
    """'mappo+arf/sampled' -> 'MAPPO (0-bit) + ARF MCS, sampled'."""
    if policy in LABELS:
        return LABELS[policy]
    if "/" not in policy:
        return policy
    learner, mode = policy.split("/")
    key, mcs, *tag = learner.split("+")
    return f"{LEARNERS[key][0]}{MCS_LABELS[mcs]}{' + RL fine-tuning' if tag else ''}, {mode}"


def make_oracle_env(args, topo, load: float):
    experiment = ExperimentConfig.from_dict(load_config(args.config))
    traffic = dict(experiment.env.traffic, traffic_load_ratio=0.0,
                   poisson_lambda_min=load, poisson_lambda_max=load, init_fill_ratio=0.0)
    env_cfg = replace(experiment.env, impl="qh_v2", max_episodes=args.episode_len,
                      traffic=traffic, allow_mute=True, fading={"model": args.fading, "rho": args.fading_rho})
    return make_env(env_cfg, topology=topo, topology_file=experiment.topology_file)


class LocalCSIObs:
    """Env wrapper that appends, for every AP, the instantaneous power gain of its own links (AP i -> its STAs)
    in the slot about to be played, as 10 log10(g) / 10 (0 = mean channel). An AP measures these links by
    sounding its own STAs; it sees no gain of another AP's links. Zero without fading."""

    def __init__(self, env):
        self.env = env

    def __getattr__(self, name):
        return getattr(self.env, name)

    def _augment(self, obs: np.ndarray) -> np.ndarray:
        gain = self.env.interference.fading_gain
        own = np.zeros((obs.shape[0], self.env.k_stas), dtype=np.float32)
        if gain is not None:
            for i in range(obs.shape[0]):
                n = len(self.env.topo.sta_positions[i])
                own[i, :n] = np.log10(np.maximum(gain[i, i, :n], 1e-6))
        return np.concatenate([obs, own], axis=1)

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        return self._augment(obs), info

    def step(self, action):
        obs, reward, done, truncated, info = self.env.step(action)
        return self._augment(obs), reward, done, truncated, info


class LPTeacher:
    """LP time-sharing teacher (lp_mw, src/training/lp_scheduler.py) as a callable teacher(env).

    It plans with the mean link tables and the given arrival rate, and its deficit counter advances along
    whatever trajectory it labels (the student's own states during training). reset() starts a new episode."""

    def __init__(self, lam: float, name: str = "lp_mw", period: int = 20, mcs_mode: str = "plan", plan_env=None):
        self.lam = lam
        self.sched = LPScheduler(name, lam, period=period, mcs_mode=mcs_mode, plan_env=plan_env)

    def reset(self) -> None:
        self.sched.reset()

    def __call__(self, env) -> np.ndarray:
        return self.sched.act(env)


def run_episode(env, act, observe, seed: int, teacher=None) -> tuple[float, float] | tuple[float, float, float]:
    """Returns (system throughput, arrival bound = initial backlog + all arrivals).

    With `teacher` given, also returns the imitation fidelity: the fraction of AP decisions (STA or mute) in
    which the policy picks the teacher's choice for the state the policy reached."""
    obs, _ = env.reset(seed=seed)
    if teacher is not None:
        teacher.reset()
    bound = float(env.queues().sum())
    total, done, agree, decisions = 0.0, False, 0, 0
    while not done:
        bound += float(env.peek_arrivals().sum())
        action = act(obs)
        if teacher is not None:
            label = np.asarray(teacher(env))
            agree += int((np.asarray(action)[0::2] == label[0::2]).sum())
            decisions += len(label) // 2
        obs, _, done, _, info = env.step(action)
        if observe:
            observe(info)
        total += info["system_throughput"]
    if teacher is not None:
        return total, bound, agree / max(decisions, 1)
    return total, bound


TRAIN_KEYS = ("episodes", "episodes_per_update", "gamma", "entropy_floor", "bc_episodes", "bc_epochs",
              "teacher", "teacher_coef", "teacher_decay", "clock_period", "msg_bits", "msg_teacher_coef", "mask_empty",
              "fading", "lp_mcs_mode", "local_csi", "finetune_episodes", "shift", "ppo_coef",
              "clip", "lr", "entropy_coef", "ppo_epochs")


def job_name(job: tuple) -> str:
    return "_".join(str(part) for part in job)


def run_job(args, job: tuple) -> list[dict]:
    """job = ("baselines", load, topo, seed) or ("learner", load, topo, seed, learner, mcs).

    Each finished job is written to <out>/jobs/<name>.json; a re-run returns that file instead of
    recomputing, so an interrupted sweep resumes where it stopped.
    """
    path = os.path.join(args.out, "jobs", job_name(job) + ".json")
    if os.path.exists(path):
        with open(path) as handle:
            return json.load(handle)["rows"]

    kind, load, topo_id, seed = job[:4]
    torch.set_num_threads(1)
    topo = get_registry(args.topology_file).get(topo_id)
    # Scenario S4 (--shift > 0): training and the teacher's plan use `topo`; every evaluation runs after every
    # STA has moved by `shift` m in a random direction (association unchanged), without retraining or re-planning.
    plan_env = None
    if args.shift > 0:
        from staleness_eval import displace
        plan_env = make_oracle_env(args, topo, load)
        plan_env.reset(seed=0)
        env = make_oracle_env(args, displace(topo, args.shift, np.random.default_rng((seed, 0, int(round(100 * args.shift))))), load)
    else:
        env = make_oracle_env(args, topo, load)
    eval_seed = 10_000 + seed
    rows, extra = [], {}

    def record(policy, thp, bound, fidelity=None):
        row = {"load": load, "topology": topo_id, "seed": seed, "policy": policy,
               "throughput": thp, "arrival_bound": bound}
        if fidelity is not None:
            row["fidelity"] = fidelity
        rows.append(row)

    if kind == "baselines":
        # With fading and genie MCS, every baseline transmits at the MCS that the instantaneous SINR supports,
        # as the learners do, so that the comparison isolates the choice of transmitters.
        benv = MCS_CONTROL["genie"](env) if ((args.fading != "none" or args.shift > 0) and "genie" in args.mcs) else env
        if args.shift > 0:
            from e0_upper_bound import u_rate
            env.reset(seed=eval_seed)
            n_h = max(0, args.episode_len - env.harsh_start_step) if env.harsh_mode_enabled else 0
            u0 = u_rate(env, False, load)
            u_ep = (args.episode_len - n_h) * u0 + n_h * (u_rate(env, True, load) if n_h else u0)
            record("U", u_ep, 0.0)
            fresh = LPTeacher(load, "lp_clock", args.lp_period, args.lp_mcs_mode)
            record(f"lp_clock{args.lp_period}_fresh", *run_episode(benv, lambda o, t=fresh: t(benv), None, eval_seed))
        for name in BASELINES + (["causal_oracle"] if args.causal_oracle else []):
            policy = BaselinePolicy(name, seed=eval_seed)
            record(name, *run_episode(benv, lambda o, p=policy: p.act(benv), policy.observe, eval_seed))
        if args.teacher in ("lp", "lp_clock"):
            for name in ("lp_mw", "lp_clock"):
                lp = LPTeacher(load, name, args.lp_period, args.lp_mcs_mode, plan_env)
                record(name if name == "lp_mw" else f"lp_clock{args.lp_period}",
                       *run_episode(benv, lambda o, t=lp: t(benv), None, eval_seed))
    else:
        key, mcs = job[4:]
        _, cls = LEARNERS[key]
        mcs_wrap = MCS_CONTROL[mcs] or (lambda e: e)
        period = env.n_aps if args.clock_period < 0 else args.clock_period
        base_wrap = (lambda e: LocalCSIObs(mcs_wrap(e))) if args.local_csi else mcs_wrap
        wrap = (lambda e: ClockObs(base_wrap(e), period)) if period > 0 else base_wrap
        obs_dim = env.obs_dim + max(period, 0) + (env.k_stas if args.local_csi else 0)
        # With link adaptation the learner only picks STA / mute: a single dummy MCS output.
        n_mcs = env.mcs_table.n_mcs if mcs == "learned" else 1
        learner = cls(obs_dim, env.n_aps, env.k_stas, env.valid_sta_counts, n_mcs=n_mcs, seed=seed,
                      gamma=args.gamma, entropy_floor=args.entropy_floor,
                      teacher_coef=args.teacher_coef, teacher_decay=args.teacher_decay,
                      mask_empty=args.mask_empty, ppo_coef=args.ppo_coef,
                      clip=args.clip, lr=args.lr, entropy_coef=args.entropy_coef, epochs=args.ppo_epochs,
                      **({"msg_bits": args.msg_bits, "msg_teacher_coef": args.msg_teacher_coef}
                         if key == "mappo_msg" else {}))
        train_env = wrap(make_oracle_env(args, topo, load))   # S4: the topology before the STAs moved
        reward_scale = 1.0 / (10.0 * env.n_aps)
        if args.teacher in ("lp", "lp_clock"):
            teacher = LPTeacher(load, "lp_mw" if args.teacher == "lp" else "lp_clock", args.lp_period, args.lp_mcs_mode)
        else:
            teacher = lambda e: exact_oracle_actions(e, causal=(args.teacher == "causal"))
        start = time.time()
        if args.bc_episodes > 0:
            data = collect_teacher_data(train_env, teacher, args.bc_episodes, reward_scale, args.gamma, seed)
            extra["bc_loss"] = learner.pretrain(data["obs"], data["actions"], data["returns"], epochs=args.bc_epochs)
            extra["teacher_throughput"] = data["throughput"]
        curve = train_mappo(train_env, learner, args.episodes, reward_scale=reward_scale, seed=seed,
                            episodes_per_update=args.episodes_per_update,
                            teacher=teacher if args.teacher_coef > 0 else None)
        extra.update({"train_seconds": time.time() - start, "curve": curve,
                      "train_config": {k: getattr(args, k) for k in TRAIN_KEYS}})
        eval_env = wrap(env)

        def evaluate(tag):
            for mode in ("argmax", "sampled"):
                torch.manual_seed(eval_seed)
                act = lambda o, d=(mode == "argmax"): learner.act(o, deterministic=d)[0]
                judge = (LPTeacher(load, "lp_mw" if args.teacher == "lp" else "lp_clock", args.lp_period,
                                   args.lp_mcs_mode, plan_env) if args.teacher in ("lp", "lp_clock") else None)
                record(f"{key}+{mcs}{tag}/{mode}", *run_episode(eval_env, act, None, eval_seed, teacher=judge))

        evaluate("")
        if args.finetune_episodes > 0:
            # RL fine-tuning: continue PPO from the trained weights with the imitation term off. The learning
            # rate anneals again from its start value over the fine-tuning episodes; the entropy bonus is held at
            # 10% of its start value so that the distilled policy is not flattened.
            set_progress = learner.set_progress

            def finetune_progress(frac, f=set_progress):
                f(frac)
                learner.teacher_coef = 0.0
                learner.entropy_coef = 0.1 * learner.entropy_coef_start

            learner.set_progress = finetune_progress
            start = time.time()
            extra["finetune_curve"] = train_mappo(train_env, learner, args.finetune_episodes,
                                                  reward_scale=reward_scale, seed=seed + 50_000,
                                                  episodes_per_update=args.episodes_per_update, teacher=None)
            extra["finetune_seconds"] = time.time() - start
            evaluate("+ft")

    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".tmp", "w") as handle:
        json.dump({"job": list(job), "rows": rows, **extra}, handle)
    os.replace(path + ".tmp", path)
    print(f"[{job_name(job)}] " + " | ".join(f"{r['policy']}: {r['throughput']:.0f}" for r in rows)
          + (f" | train {extra['train_seconds']:.0f}s" if extra else ""), flush=True)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/qh_ctde.yaml")
    parser.add_argument("--topos", nargs="+", default=[f"T{i}" for i in range(1, 7)],
                        help="topology IDs, 'group:<name>' or 'all' (resolved in --topology-file)")
    parser.add_argument("--topology-file", default="configs/topologies.yaml")
    parser.add_argument("--loads", nargs="+", type=float, default=[1.0, 5.0],
                        help="Poisson arrivals per STA per slot")
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--episode-len", type=int, default=200)
    parser.add_argument("--learners", nargs="*", default=["mappo"], choices=list(LEARNERS))
    parser.add_argument("--mcs", nargs="+", default=["learned"], choices=list(MCS_CONTROL),
                        help="MCS control for learners: learned (action head), arf, genie")
    parser.add_argument("--fading", default="none", choices=["none", "rayleigh", "gauss_markov"],
                        help="small-scale fading: none (deterministic path loss), per-slot Rayleigh block fading, "
                             "or Rayleigh fading correlated across slots (first-order Gauss-Markov)")
    parser.add_argument("--fading-rho", type=float, default=0.0,
                        help="lag-one correlation of the complex gain for --fading gauss_markov, "
                             "e.g. J0(2 pi f_D T_slot) = 0.996 for 1 m/s at 6 GHz and 1 ms slots")
    parser.add_argument("--episodes", type=int, default=600)
    parser.add_argument("--episodes-per-update", type=int, default=4)
    parser.add_argument("--out", default="experiments/oracle_gap_results_envv2")
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--causal-oracle", action="store_true",
                        help="also run the causal oracle (exact search on pre-arrival queues) as a baseline")
    parser.add_argument("--gamma", type=float, default=0.99, help="PPO discount factor")
    parser.add_argument("--entropy-floor", type=float, default=0.0,
                        help="entropy bonus never decays below this fraction of its start value")
    parser.add_argument("--teacher", default="causal", choices=["causal", "genie", "lp", "lp_clock"],
                        help="oracle used as the distillation teacher (causal: pre-arrival queues)")
    parser.add_argument("--lp-period", type=int, default=20,
                        help="period of the lp_clock teacher; use --clock-period with the same value")
    parser.add_argument("--bc-episodes", type=int, default=0,
                        help="teacher episodes for behavior-cloning pre-training (0 = none)")
    parser.add_argument("--bc-epochs", type=int, default=20)
    parser.add_argument("--teacher-coef", type=float, default=0.0,
                        help="weight of the imitation term during PPO (0 = none)")
    parser.add_argument("--clip", type=float, default=0.2, help="PPO clipping parameter epsilon")
    parser.add_argument("--lr", type=float, default=3e-4, help="Adam learning rate (annealed linearly to 5%%)")
    parser.add_argument("--entropy-coef", type=float, default=0.01, help="start value of the entropy bonus")
    parser.add_argument("--ppo-epochs", type=int, default=4, help="PPO epochs per update")
    parser.add_argument("--ppo-coef", type=float, default=1.0,
                        help="weight of the PPO actor loss and entropy bonus; 0 with a constant teacher "
                             "(--teacher-decay 1e9) gives imitation only (behavior cloning with DAgger labels)")
    parser.add_argument("--msg-bits", type=int, default=1,
                        help="bits per AP per slot for the mappo_msg learner (one broadcast round)")
    parser.add_argument("--msg-teacher-coef", type=float, default=0.0,
                        help="mappo_msg: weight of the intention-message target (teacher's own action) "
                             "within the imitation term; 0 = messages learned end to end only")
    parser.add_argument("--mask-empty", action="store_true",
                        help="learners cannot target a STA whose observed (pre-arrival) queue is empty")
    parser.add_argument("--clock-period", type=int, default=0,
                        help="append a one-hot slot phase (step mod period) to every AP's observation "
                             "(ClockObs, a shared TSF timer: 0 bits of messages); 0 = off, -1 = number of APs")
    parser.add_argument("--lp-mcs-mode", default="plan", choices=["plan", "ergodic"],
                        help="rates the LP teacher plans with: plan (mean channel) or ergodic (expected delivery "
                             "under i.i.d. Rayleigh fading at the genie MCS, scenario S3)")
    parser.add_argument("--shift", type=float, default=0.0,
                        help="scenario S4: evaluate after every STA moved by this many metres (random direction), "
                             "with the learners and the LP teacher's plan kept from the original topology")
    parser.add_argument("--local-csi", action="store_true",
                        help="append the instantaneous power gain of every AP's own links to its observation")
    parser.add_argument("--finetune-episodes", type=int, default=0,
                        help="after training and evaluation, RL fine-tuning episodes without the imitation term; "
                             "the fine-tuned policy is recorded as <learner>+<mcs>+ft/<mode>")
    parser.add_argument("--teacher-decay", type=float, default=0.5,
                        help="fraction of training over which the imitation weight decays to 0")
    args = parser.parse_args()
    if args.quick:
        args.topos, args.loads, args.seeds, args.episode_len, args.episodes = ["T3", "T6"], [1.0], 1, 50, 8

    registry = get_registry(args.topology_file)
    topos = []
    for selector in args.topos:
        if selector == "all":
            topos += registry.ids()
        elif selector.startswith("group:"):
            topos += registry.group_ids(selector.split(":", 1)[1])
        else:
            topos.append(selector)
    args.topos = list(dict.fromkeys(topos))

    os.makedirs(args.out, exist_ok=True)
    jobs = []
    for load in args.loads:
        for t in args.topos:
            for seed in range(args.seeds):
                jobs.append(("baselines", load, t, seed))
                jobs += [("learner", load, t, seed, key, mcs) for key in args.learners for mcs in args.mcs]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = [row for job_rows in pool.map(run_job, [args] * len(jobs), jobs) for row in job_rows]

    with open(os.path.join(args.out, "oracle_gap.csv"), "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(dict.fromkeys(k for r in rows for k in r)), restval="")
        writer.writeheader()
        writer.writerows(rows)
    summary = summarize(rows, args)
    with open(os.path.join(args.out, "summary.json"), "w") as handle:
        json.dump(summary, handle, indent=2)
    print_table(summary)
    plot(summary, os.path.join(args.out, "oracle_gap.png"))


def summarize(rows: list[dict], args) -> dict:
    policies = list(dict.fromkeys(r["policy"] for r in rows))
    summary = {"config": {k: v for k, v in vars(args).items() if k != "out"},
               "policies": policies, "results": {}}
    for load in sorted({r["load"] for r in rows}):
        per_load = {}
        for topo in dict.fromkeys(r["topology"] for r in rows):
            sel = [r for r in rows if r["load"] == load and r["topology"] == topo]
            ref = np.array([r["throughput"] for r in sel if r["policy"] == REFERENCE])
            entry = {"arrival_bound": float(np.mean([r["arrival_bound"] for r in sel]))}
            for policy in policies:
                thp = np.array([r["throughput"] for r in sel if r["policy"] == policy])
                ratio = thp / np.maximum(ref, 1e-9)
                entry[policy] = {"mean": float(thp.mean()), "std": float(thp.std()),
                                 "ratio_to_oracle": float(ratio.mean()), "ratio_std": float(ratio.std())}
            per_load[topo] = entry
        summary["results"][str(load)] = per_load
    return summary


def print_table(summary: dict) -> None:
    policies = summary["policies"]
    for load, per_load in summary["results"].items():
        print(f"\n== load λ={load} (throughput, % of exact oracle) ==")
        print(f"{'topology':8s} " + " ".join(f"{p[:15]:>15s}" for p in policies) + f" {'arrivals':>9s}")
        for topo, entry in per_load.items():
            cells = [f"{entry[p]['mean']:6.0f} ({100 * entry[p]['ratio_to_oracle']:3.0f}%)" for p in policies]
            print(f"{topo:8s} " + " ".join(f"{c:>15s}" for c in cells) + f" {entry['arrival_bound']:9.0f}")


def plot(summary: dict, path: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Reference categorical slots in fixed order, keyed by policy (never by rank).
    palette = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
    order = [p for p in summary["policies"] if p != REFERENCE]
    colors = {p: palette[i % len(palette)] for i, p in enumerate(order)}
    loads = list(summary["results"])
    fig, axes = plt.subplots(len(loads), 1, figsize=(12, 3.6 * len(loads)), squeeze=False)
    for ax, load in zip(axes[:, 0], loads):
        per_load = summary["results"][load]
        topos = list(per_load)
        x = np.arange(len(topos))
        width = 0.84 / len(order)
        for k, policy in enumerate(order):
            vals = [100 * per_load[t][policy]["ratio_to_oracle"] for t in topos]
            errs = [100 * per_load[t][policy]["ratio_std"] for t in topos]
            ax.bar(x + (k - (len(order) - 1) / 2) * width, vals, width * 0.9, yerr=errs, color=colors[policy],
                   label=label(policy), error_kw={"elinewidth": 0.8, "ecolor": "#52514e", "capsize": 2})
        ax.axhline(100, color="#0b0b0b", linewidth=1.2, linestyle="--", label="Exact oracle (100%)")
        ax.set_xticks(x, topos, color="#0b0b0b")
        ax.set_ylabel("Throughput (% of oracle)", color="#52514e")
        ax.set_title(f"env v2, Poisson load λ = {load} packets / STA / slot", loc="left", fontsize=11, color="#0b0b0b")
        ax.set_ylim(0, 115)
        ax.grid(axis="y", color="#e5e4e0", linewidth=0.6)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0, 0].legend(ncol=4, fontsize=8, frameon=False, loc="upper left", bbox_to_anchor=(0, 1.36))
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    print(f"\nsaved {path}")


if __name__ == "__main__":
    main()
