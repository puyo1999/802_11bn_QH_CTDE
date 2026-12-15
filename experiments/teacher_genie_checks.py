"""review_checks.teacher_job with every policy under GenieMCS, as the students (scenario S1).
Writes experiments/review_checks/teacher_genie/<topo>.json with the keys of review_checks/teacher.
usage: python experiments/teacher_genie_checks.py"""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)

import torch  # noqa: E402

from oracle_gap import LPTeacher, make_oracle_env, run_episode  # noqa: E402
from review_checks import (LOAD, OUT, TOPOS, MaxWeight, PairLimitedLP, env_args, eval_seeds,  # noqa: E402
                           u_episode)
from src.envs.mcs_control import MCS_CONTROL  # noqa: E402
from src.envs.topology_registry import get_registry  # noqa: E402
from src.training.baseline_policies import BaselinePolicy  # noqa: E402


def job(topo_id):
    path = os.path.join(OUT, "teacher_genie", f"{topo_id}.json")
    if os.path.exists(path):
        return path
    torch.set_num_threads(1)
    topo = get_registry("configs/topologies_random.yaml").get(topo_id)
    res = {}
    for ep_len in (200, 1000):
        raw = make_oracle_env(env_args(ep_len), topo, LOAD)
        raw.reset(seed=0)
        res[f"U_{ep_len}"] = u_episode(raw, ep_len)
        env = MCS_CONTROL["genie"](raw)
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
    print("teacher_genie", topo_id, flush=True)
    return path


if __name__ == "__main__":
    with ProcessPoolExecutor(4) as ex:
        list(ex.map(job, TOPOS))
