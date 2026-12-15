"""Why does the imitation-only student deliver more than the LP teacher (kappa > 100 %)? Scenario S1, load 5.

usage:
  python experiments/kappa_excess.py run --workers 4          # retrain the seed-0 students of review_checks, analyse
  python experiments/kappa_excess.py summary > experiments/kappa_excess_summary.txt

The student is retrained with the configuration of review_checks.student_job (imitation only, seed 0); the
retrained student is checked against the stored throughput of review_checks/student/<topo>_0.json.

For every slot of the ten evaluation episodes (deterministic execution, synchronized clocks), every AP decision is
classified against the periodic LP teacher (P = 20) queried on the state that the student reached:
  - plan:     the STA of the teacher's cycle entry for the AP (or mute), before the empty-queue rule;
  - label:    the teacher's action (plan, or mute if the planned STA's queue is empty);
  - student:  the student's action, reduced to its effect (a STA with an empty queue sends nothing = mute).
Effective disagreements (student effect != label) are split by
  E  the planned STA's queue is empty, the teacher mutes, and the student serves another STA with a nonempty queue;
  O  every other effective disagreement.
For every slot with an effective disagreement, the delivery of the student's joint action is compared with the
delivery of the teacher's joint action on a copy of the same state (one-slot counterfactual).
Results: experiments/kappa_excess/<topo>.json
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)

from oracle_gap import LEARNERS, LPTeacher, make_oracle_env  # noqa: E402
from review_checks import LOAD, P0, TOPOS, PhaseObs, env_args, eval_seeds, u_episode  # noqa: E402
from src.agents.mappo import collect_teacher_data, train_mappo  # noqa: E402
from src.envs.mcs_control import MCS_CONTROL  # noqa: E402
from src.envs.topology_registry import get_registry  # noqa: E402
from src.training.lp_scheduler import LPScheduler, clock_cycle, prospective_harsh  # noqa: E402

OUT = os.path.join(HERE, "kappa_excess")
REF = os.path.join(HERE, "review_checks", "student")


class PlanTeacher:
    """lp_clock (P0) that also returns the planned STA per AP before the empty-queue rule."""

    def __init__(self):
        self.lp = LPScheduler("lp_clock", LOAD, period=P0)

    def reset(self):
        self.lp.reset()

    def __call__(self, env):
        lp = self.lp
        harsh = prospective_harsh(env)
        combos, _, mcs, *_ = lp._tables(env, harsh)
        support, p, _ = lp._plan(env, harsh)
        if harsh not in lp.cycles:
            lp.cycles[harsh] = (clock_cycle(p, P0), p.copy())
        row = support[lp.cycles[harsh][0][lp.slot % P0]]
        lp.slot += 1
        plan = [int(combos[row, i]) for i in range(env.n_aps)]
        return plan, [int(mcs[row, i]) for i in range(env.n_aps)]


def joint(env, stas, ms):
    mute = env.k_stas
    out = []
    for s, m in zip(stas, ms):
        out.extend((mute, 0) if s < 0 else (s, m))
    return np.asarray(out, dtype=np.int32)


def analyse_episode(env, learner, seed):
    obs, _ = env.reset(seed=seed)
    teacher = PlanTeacher()
    teacher.reset()
    total, done = 0.0, False
    cnt = {"decisions": 0, "raw_disagree": 0, "eff_disagree": 0, "A": 0, "B": 0, "O": 0}
    gain = {"A": 0.0, "B": 0.0, "O": 0.0, "mixed": 0.0}
    slots = {"A": 0, "B": 0, "O": 0, "mixed": 0}
    genie = MCS_CONTROL["genie"]
    while not done:
        action = learner.act(obs, deterministic=True)[0]
        plan, ms = teacher(env)
        q = env.queues()
        qa = np.clip(q + env.peek_arrivals(), 0, env.queue_max_size)  # queues at transmission (genie wrapper rule)
        label = [s if s >= 0 and q[i, s] > 0 else -1 for i, s in enumerate(plan)]  # teacher rule: queue before arrivals
        stu = [int(a) if int(a) < env.k_stas else -1 for a in action[0::2]]
        eff_s = [s if s >= 0 and qa[i, s] > 0 else -1 for i, s in enumerate(stu)]
        eff_t = [s if s >= 0 and qa[i, s] > 0 else -1 for i, s in enumerate(label)]
        kinds = set()
        for i in range(env.n_aps):
            cnt["decisions"] += 1
            if stu[i] != label[i]:
                cnt["raw_disagree"] += 1
            if eff_s[i] != eff_t[i]:
                cnt["eff_disagree"] += 1
                if plan[i] >= 0 and label[i] < 0 and eff_s[i] == plan[i]:
                    k = "A"  # planned STA empty before arrivals, refilled by this slot's arrivals; student serves it
                elif plan[i] >= 0 and label[i] < 0 and eff_s[i] >= 0:
                    k = "B"  # teacher mutes for an empty planned STA; student serves another nonempty STA
                else:
                    k = "O"
                cnt[k] += 1
                kinds.add(k)
        if kinds:
            alt = genie(copy.deepcopy(env.env.env))
            _, _, _, _, info_t = alt.step(joint(env, label, ms))
        obs, _, done, _, info = env.step(action)
        if kinds:
            key = kinds.pop() if len(kinds) == 1 else "mixed"
            gain[key] += info["system_throughput"] - info_t["system_throughput"]
            slots[key] += 1
        total += info["system_throughput"]
    return total, cnt, gain, slots


def teacher_episode(env, seed):
    env.reset(seed=seed)
    t = LPTeacher(LOAD, "lp_clock", P0)
    t.reset() if hasattr(t, "reset") else None
    total, done = 0.0, False
    while not done:
        _, _, done, _, info = env.step(t(env))
        total += info["system_throughput"]
    return total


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
    start = time.time()
    data = collect_teacher_data(train_env, teacher, 20, 1.0 / (10.0 * env.n_aps), 0.99, seed)
    learner.pretrain(data["obs"], data["actions"], data["returns"], epochs=20)
    train_mappo(train_env, learner, 1000, reward_scale=1.0 / (10.0 * env.n_aps), seed=seed, episodes_per_update=4,
                teacher=teacher)
    res = {"train_seconds": time.time() - start, "episodes": []}
    eval_env = PhaseObs(genie(env), P0)
    for s in eval_seeds(seed):
        torch.manual_seed(s)
        thp, cnt, gain, slots = analyse_episode(eval_env, learner, s)
        t_lp = teacher_episode(genie(make_oracle_env(args, topo, LOAD)), s)
        res["episodes"].append({"seed": s, "student": thp, "teacher": t_lp, "U": u_episode(env, 200),
                                "counts": cnt, "gain": gain, "slots": slots})
    os.makedirs(OUT, exist_ok=True)
    json.dump(res, open(path, "w"))
    print(topo_id, f"{res['train_seconds']:.0f}s", flush=True)
    return path


def summary():
    rows = []
    for t in TOPOS:
        p = os.path.join(OUT, f"{t}.json")
        if not os.path.exists(p):
            continue
        d = json.load(open(p))
        ref = json.load(open(os.path.join(REF, f"{t}_0.json")))
        eps = d["episodes"]
        agg = lambda key: {k: sum(e[key][k] for e in eps) for k in eps[0][key]}
        rows.append(dict(t=t, s=sum(e["student"] for e in eps), tl=sum(e["teacher"] for e in eps),
                         u=sum(e["U"] for e in eps), c=agg("counts"), g=agg("gain"), n=agg("slots"),
                         rs=sum(ref["student_nominal_argmax"]), rt=sum(ref["teacher_nominal"])))
    print(f"== kappa > 100 %: imitation-only MAPPO (seed 0, deterministic) vs LP teacher P=20, S1, {len(rows)} "
          "topologies, 10 episodes each")
    print("A: planned STA empty before this slot's arrivals (teacher mutes), refilled by them, student serves it")
    print("B: teacher mutes for an empty planned STA, student serves another STA with a nonempty queue")
    print("O: every other effective disagreement (queues at transmission time)")
    print("gains: student - teacher delivery in the same slot state (one-slot counterfactual), packets over 10 episodes")
    print("topo   kappa  exc_pp  stored  F_raw  F_eff     A     B     O   gainA   gainB   gainO  gainMix")
    for r in rows:
        c, g = r["c"], r["g"]
        print(f"{r['t']}  {100*r['s']/r['tl']:6.2f}  {100*(r['s']-r['tl'])/r['u']:+6.2f}  {100*r['rs']/r['rt']:6.2f}"
              f"  {100*(1-c['raw_disagree']/c['decisions']):5.1f}  {100*(1-c['eff_disagree']/c['decisions']):5.1f}"
              f"  {c['A']:4d}  {c['B']:4d}  {c['O']:4d}  {g['A']:+6.0f}  {g['B']:+6.0f}  {g['O']:+6.0f}  {g['mixed']:+6.0f}")
    k = np.array([100 * r["s"] / r["tl"] for r in rows])
    exc = np.array([100 * (r["s"] - r["tl"]) / r["u"] for r in rows])
    print(f"mean kappa {k.mean():.2f} (stored run {np.mean([100*r['rs']/r['rt'] for r in rows]):.2f}); excess "
          f"{exc.mean():+.3f} pp of U; student above teacher on {int((exc > 0).sum())}/{len(rows)} topologies")
    C = {k2: sum(r["c"][k2] for r in rows) for k2 in rows[0]["c"]}
    G = {k2: sum(r["g"][k2] for r in rows) for k2 in rows[0]["g"]}
    N = {k2: sum(r["n"][k2] for r in rows) for k2 in rows[0]["n"]}
    ee = C["eff_disagree"]
    print(f"decisions {C['decisions']}, raw disagreements {C['raw_disagree']} "
          f"({100*C['raw_disagree']/C['decisions']:.2f}%), effective {ee} ({100*ee/C['decisions']:.2f}%)")
    for k2 in ("A", "B", "O"):
        print(f"  {k2}: {C[k2]} decisions ({100*C[k2]/max(ee,1):.1f}% of effective), slots with only {k2}: {N[k2]}, "
              f"gain {G[k2]:+.0f} packets ({G[k2]/max(N[k2],1):+.2f} per slot)")
    print(f"  mixed slots {N['mixed']}, gain {G['mixed']:+.0f}")
    tot = sum(r["s"] - r["tl"] for r in rows)
    print(f"sum of one-slot gains {sum(G.values()):+.0f} packets vs episode excess student - teacher {tot:+.0f} packets")
    gA = np.array([100 * r["g"]["A"] / r["u"] for r in rows])
    gB = np.array([100 * r["g"]["B"] / r["u"] for r in rows])
    gO = np.array([100 * (r["g"]["O"] + r["g"]["mixed"]) / r["u"] for r in rows])
    print(f"per topology mean, pp of U: excess {exc.mean():+.3f}, gain A {gA.mean():+.3f}, B {gB.mean():+.3f}, "
          f"O+mixed {gO.mean():+.3f}")
    if len(rows) > 3:
        from scipy.stats import spearmanr
        r_, p_ = spearmanr(gA + gB, exc)
        print(f"Spearman(gain A+B, excess) over topologies: {r_:.2f} (p={p_:.2g})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["run", "summary"])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--topos", nargs="*", default=TOPOS)
    a = ap.parse_args()
    if a.mode == "summary":
        summary()
        return
    with ProcessPoolExecutor(a.workers) as ex:
        for _ in ex.map(job, a.topos):
            pass


if __name__ == "__main__":
    main()
