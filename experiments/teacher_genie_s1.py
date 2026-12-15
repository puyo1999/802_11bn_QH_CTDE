"""S1: the periodic LP teacher (P = 20) under the same genie link adaptation as the students.

In S1 the baselines of oracle_gap.py run on the plain environment, so the teacher transmits at the MCS of its
plan, whereas the students' actions pass through GenieMCS (MCS for the transmit set that actually transmits).
This script re-evaluates the teacher with GenieMCS on the evaluation episodes of the main experiments and writes
experiments/teacher_genie_s1.json: {topology: {seed: {"plan_mcs": T, "genie": T}}}.
usage: python experiments/teacher_genie_s1.py
"""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)

from oracle_gap import LPTeacher, make_oracle_env, run_episode  # noqa: E402
from review_checks import env_args  # noqa: E402
from src.envs.mcs_control import MCS_CONTROL  # noqa: E402
from src.envs.topology_registry import get_registry  # noqa: E402

JOBS = ([("configs/topologies_random.yaml", f"L{i:02d}", s) for i in range(20) for s in (0, 1)]
        + [("configs/topologies.yaml", t, s) for t in ("T1", "T5", "T6") for s in range(5)])


def job(j):
    path, topo_id, seed = j
    topo = get_registry(path).get(topo_id)
    out = {}
    for name, wrap in (("plan_mcs", lambda e: e), ("genie", MCS_CONTROL["genie"])):
        env = wrap(make_oracle_env(env_args(200), topo, 5.0))
        t = LPTeacher(5.0, "lp_clock", 20)
        out[name] = run_episode(env, lambda o, t=t, e=env: t(e), None, 10_000 + seed)[0]
    return topo_id, seed, out


if __name__ == "__main__":
    res = {}
    with ProcessPoolExecutor(4) as ex:
        for topo_id, seed, out in ex.map(job, JOBS):
            res.setdefault(topo_id, {})[str(seed)] = out
    json.dump(res, open(os.path.join(HERE, "teacher_genie_s1.json"), "w"), indent=1)
    print(json.dumps(res["L00"]))
