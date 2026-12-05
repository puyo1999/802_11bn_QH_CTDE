"""
experiments/lp_baseline.py
Model-based time-sharing schedulers (src/training/lp_scheduler.py) on the random topologies, with the
same environment, evaluation seeds and episode length as experiments/oracle_gap.py, so that the rows can be
joined with the stored learner results. co_tdma and exact_oracle are re-run as a consistency check.

    python experiments/lp_baseline.py --loads 5 8 --topos group:stage2
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
from argparse import Namespace
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from oracle_gap import make_oracle_env, run_episode  # noqa: E402
from src.envs.topology_registry import get_registry  # noqa: E402
from src.training.baseline_policies import BaselinePolicy  # noqa: E402
from src.training.lp_scheduler import LPScheduler  # noqa: E402

TOPOLOGY_FILE = "configs/topologies_random.yaml"


def run(job):
    load, topo_id, seed, episode_len = job
    args = Namespace(config="configs/qh_ctde.yaml", episode_len=episode_len, fading="none", fading_rho=0.0)
    env = make_oracle_env(args, get_registry(TOPOLOGY_FILE).get(topo_id), load)
    eval_seed = 10_000 + seed
    rows = []
    for name in ("exact_oracle", "co_tdma"):
        pol = BaselinePolicy(name, seed=eval_seed)
        thp, bound = run_episode(env, lambda o, p=pol: p.act(env), pol.observe, eval_seed)
        rows.append((name, thp, bound))
    for name in ("lp_ts", "lp_mw"):
        pol = LPScheduler(name, load)
        thp, bound = run_episode(env, lambda o, p=pol: p.act(env), None, eval_seed)
        rows.append((name, thp, bound))
    print(topo_id, load, " ".join(f"{n}={t:.0f}" for n, t, _ in rows), flush=True)
    return [{"load": load, "topology": topo_id, "seed": seed, "policy": n, "throughput": t, "arrival_bound": b}
            for n, t, b in rows]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--loads", nargs="+", type=float, default=[5.0, 8.0])
    ap.add_argument("--topos", nargs="+", default=["group:stage2"])
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--episode-len", type=int, default=200)
    ap.add_argument("--out", default="experiments/lp_baseline_results")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    args = ap.parse_args()
    reg = get_registry(TOPOLOGY_FILE)
    topos = []
    for s in args.topos:
        topos += reg.group_ids(s.split(":", 1)[1]) if s.startswith("group:") else [s]
    jobs = [(l, t, s, args.episode_len) for l in args.loads for t in topos for s in range(args.seeds)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = [r for rs in pool.map(run, jobs) for r in rs]
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "lp_baseline.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
