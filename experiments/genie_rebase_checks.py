"""S1 teacher references of the checks under GenieMCS (as the students): FIFO delay of the LP teachers and MaxWeight
(extension_checks tdelay), and the LP teacher with per-AP clock offsets (review_checks student mode, drift/async).
Throughput of the teacher variants under GenieMCS: review_checks/teacher_genie (teacher_genie_checks.py).
usage: python experiments/genie_rebase_checks.py
Results: experiments/extension_checks/tdelay_genie/<topo>.json, experiments/review_checks/offset_genie/<topo>.json
"""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)

import torch  # noqa: E402

from extension_checks import run_delay  # noqa: E402
from oracle_gap import LPTeacher, make_oracle_env, run_episode  # noqa: E402
from review_checks import LOAD, TOPOS, MaxWeight, OffsetTeacher, env_args, eval_seeds, offsets  # noqa: E402
from src.envs.mcs_control import MCS_CONTROL  # noqa: E402
from src.envs.topology_registry import get_registry  # noqa: E402


def job(topo_id):
    torch.set_num_threads(1)
    topo = get_registry("configs/topologies_random.yaml").get(topo_id)
    env = MCS_CONTROL["genie"](make_oracle_env(env_args(), topo, LOAD))
    p1 = os.path.join(HERE, "extension_checks", "tdelay_genie", f"{topo_id}.json")
    if not os.path.exists(p1):
        res = {}
        pols = {f"lp_clock_P{P}": (lambda P=P: LPTeacher(LOAD, "lp_clock", P)) for P in (5, 10, 20, 40, 80)}
        pols["maxweight"] = MaxWeight
        for name, make in pols.items():
            rs = []
            for s in eval_seeds(0):
                t = make()
                t.reset()
                rs.append(run_delay(env, lambda o, t=t: t(env), s))
            res[name] = rs
        os.makedirs(os.path.dirname(p1), exist_ok=True)
        json.dump(res, open(p1, "w"))
    p2 = os.path.join(HERE, "review_checks", "offset_genie", f"{topo_id}.json")
    if not os.path.exists(p2):
        res = {}
        for cond in ("nominal", "drift", "async"):
            tv = []
            for s in eval_seeds(0):
                t = OffsetTeacher()
                t.set_offsets(offsets(cond, env.n_aps, s))
                tv.append(run_episode(env, lambda o, t=t: t(env), None, s)[0])
            res[f"teacher_{cond}"] = tv
        os.makedirs(os.path.dirname(p2), exist_ok=True)
        json.dump(res, open(p2, "w"))
    print(topo_id, flush=True)


if __name__ == "__main__":
    with ProcessPoolExecutor(4) as ex:
        list(ex.map(job, TOPOS))
