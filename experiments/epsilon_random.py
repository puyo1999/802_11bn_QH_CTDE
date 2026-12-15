"""Epsilon-random actions at execution (scenario S1, load 5, L01 L03 L08 L17, seed 0, ten episodes).

With probability eps, independently per AP and slot, the action is replaced by a uniform draw over the AP's STAs
and mute. Applied to the imitation-only MAPPO student (deterministic execution otherwise) and, for comparison, to
the periodic LP teacher (P = 20). All policies run under GenieMCS. kappa = T / T_teacher(eps = 0), the teacher under
GenieMCS on the same episodes.
usage: python experiments/epsilon_random.py run; python experiments/epsilon_random.py summary > experiments/epsilon_random_summary.txt
Results: experiments/epsilon_random/<topo>.json
"""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)

from oracle_gap import LEARNERS, LPTeacher, make_oracle_env, run_episode  # noqa: E402
from review_checks import LOAD, P0, PhaseObs, env_args, eval_seeds, u_episode  # noqa: E402
from src.agents.mappo import collect_teacher_data, train_mappo  # noqa: E402
from src.envs.mcs_control import MCS_CONTROL  # noqa: E402
from src.envs.topology_registry import get_registry  # noqa: E402

EPS = (0.0, 0.01, 0.05, 0.1, 0.2)
TOPOS = ["L01", "L03", "L08", "L17"]
OUT = os.path.join(HERE, "epsilon_random")


def noisy(env, act, eps, rng):
    def f(o):
        a = np.asarray(act(o)).copy()
        for i in range(env.n_aps):
            if rng.random() < eps:
                n = int(env.valid_sta_counts[i])
                c = int(rng.integers(n + 1))
                a[2 * i] = c if c < n else env.k_stas
        return a
    return f


def job(topo_id, seed=0):
    path = os.path.join(OUT, f"{topo_id}.json")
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
    data = collect_teacher_data(train_env, teacher, 20, 1.0 / (10.0 * env.n_aps), 0.99, seed)
    learner.pretrain(data["obs"], data["actions"], data["returns"], epochs=20)
    train_mappo(train_env, learner, 1000, reward_scale=1.0 / (10.0 * env.n_aps), seed=seed, episodes_per_update=4,
                teacher=teacher)
    env.reset(seed=0)
    res = {"U": u_episode(env, 200)}
    s_env = PhaseObs(genie(env), P0)
    t_env = genie(make_oracle_env(args, topo, LOAD))
    for eps in EPS:
        st, te = [], []
        for s in eval_seeds(seed):
            torch.manual_seed(s)
            rng = np.random.default_rng((s, 99))
            st.append(run_episode(s_env, noisy(env, lambda o: learner.act(o, deterministic=True)[0], eps, rng),
                                  None, s)[0])
            t = LPTeacher(LOAD, "lp_clock", P0)
            rng = np.random.default_rng((s, 99))
            te.append(run_episode(t_env, noisy(env, lambda o, t=t: t(t_env), eps, rng), None, s)[0])
        res[f"student_{eps}"], res[f"teacher_{eps}"] = st, te
    os.makedirs(OUT, exist_ok=True)
    json.dump(res, open(path, "w"))
    print(topo_id, flush=True)
    return path


def summary():
    R = {t: json.load(open(os.path.join(OUT, f"{t}.json"))) for t in TOPOS}
    print("== eps-random actions at execution, S1, L01 L03 L08 L17, seed 0, ten episodes; genie MCS for all")
    print("eps    student kappa  teacher+eps kappa   student rho  teacher rho   (kappa vs teacher at eps=0, %)")
    for e in EPS:
        ks = np.mean([np.sum(R[t][f"student_{e}"]) / np.sum(R[t]["teacher_0.0"]) for t in TOPOS]) * 100
        kt = np.mean([np.sum(R[t][f"teacher_{e}"]) / np.sum(R[t]["teacher_0.0"]) for t in TOPOS]) * 100
        rs = np.mean([np.mean(R[t][f"student_{e}"]) / R[t]["U"] for t in TOPOS]) * 100
        rt = np.mean([np.mean(R[t][f"teacher_{e}"]) / R[t]["U"] for t in TOPOS]) * 100
        mn = min(np.sum(R[t][f"student_{e}"]) / np.sum(R[t]["teacher_0.0"]) for t in TOPOS) * 100
        mx = max(np.sum(R[t][f"student_{e}"]) / np.sum(R[t]["teacher_0.0"]) for t in TOPOS) * 100
        print(f"{e:<5}  {ks:7.2f} [{mn:6.2f},{mx:6.2f}]  {kt:7.2f}        {rs:7.2f}    {rt:7.2f}")


if __name__ == "__main__":
    if sys.argv[1:] == ["summary"]:
        summary()
    else:
        with ProcessPoolExecutor(4) as ex:
            list(ex.map(job, TOPOS))
