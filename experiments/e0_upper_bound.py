"""Paper 4 E0: fluid upper bound U (eq. U of the manuscript) per topology, scenario S1 (no small-scale fading).

usage: python experiments/e0_upper_bound.py [--load 5] [--episode-len 200]

Without fading, the channel state h is the interference regime of the slot (normal, or harsh after
env.harsh_start_step when harsh mode is enabled). For every regime, U_h solves the time-sharing LP
    max sum_k x_k  s.t.  x = sum_u p_u r(u, h),  sum_u p_u = 1,  p >= 0,  x_k <= lambda_k
on the true link tables (link_tables, the same tables the environment uses) and the true arrival rates
lambda_k = load. r(u, h) is the delivery at the highest MCS that the SINR of u supports, i.e., the genie MCS
of the evaluation. The episode bound is U_ep = sum over the slots of U_{h(t)}; the environments start with
empty queues (init_fill_ratio = 0), so U_ep is the fluid number of packets deliverable in one episode.
Writes experiments/e0_upper_bound.json: {topology: {"U_ep", "U_normal", "U_harsh", "n_harsh", "n_sta"}}.
"""
import argparse, json, sys
from argparse import Namespace
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.optimize import linprog

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.oracle_gap import make_oracle_env                       # noqa: E402
from src.envs.topology_registry import get_registry                                # noqa: E402
from src.training.lp_scheduler import combo_rates, enumerate_combos, solve_time_sharing   # noqa: E402
from src.training.oracle_policy import link_tables                         # noqa: E402


def u_rate(env, harsh: bool, lam: float) -> float:
    signal, interference, blocks = link_tables(env, harsh)
    combos = enumerate_combos(env)
    rates, _ = combo_rates(env, combos, signal, interference, blocks)
    n_real = [len(s) for s in env.topo.sta_positions]
    p = solve_time_sharing(combos, rates, np.full(sum(n_real), lam), n_real)
    served = np.zeros(sum(n_real))
    offset = np.concatenate([[0], np.cumsum(n_real)])
    for i, n in enumerate(n_real):
        for k in range(n):
            served[offset[i] + k] = (p * np.where(combos[:, i] == k, rates[:, i], 0.0)).sum()
    return float(np.minimum(served, lam).sum())


def per_sta(combos, rates, n_real):
    """(C, K) delivery of every real STA under every joint choice."""
    offset = np.concatenate([[0], np.cumsum(n_real)])
    r = np.zeros((len(combos), offset[-1]))
    for i, n in enumerate(n_real):
        for k in range(n):
            r[:, offset[i] + k] = np.where(combos[:, i] == k, rates[:, i], 0.0)
    return r


def u_rate_rayleigh(env, harsh: bool, lam: float, n_mc: int, seed: int = 0) -> float:
    """Ergodic LP of eq. U with i.i.d. Rayleigh power gains Exp(1) on every link: one time-sharing vector per
    sampled channel state h_m (m = 1..n_mc), the delivery constraint x_k <= lambda_k on the average over h."""
    signal, interference, blocks = link_tables(env, harsh)   # env is built without fading: mean tables
    combos = enumerate_combos(env)
    n_real = [len(s) for s in env.topo.sta_positions]
    n_c, n_k = len(combos), sum(n_real)
    rng = np.random.default_rng((seed, int(harsh), 23))
    shape = (env.n_aps, env.n_aps, env.k_stas)
    blocks_r = []
    for _ in range(n_mc):
        rates, _ = combo_rates(env, combos, signal, interference, blocks, fading=rng.exponential(1.0, size=shape))
        blocks_r.append(sparse.csr_matrix(per_sta(combos, rates, n_real).T / n_mc))     # (K, C)
    a_ub = sparse.hstack([-sparse.hstack(blocks_r), sparse.identity(n_k)]).tocsr()
    a_eq = sparse.hstack([sparse.kron(sparse.identity(n_mc), np.ones((1, n_c))),
                          sparse.csr_matrix((n_mc, n_k))]).tocsr()
    c = np.concatenate([np.zeros(n_mc * n_c), -np.ones(n_k)])
    bounds = [(0, None)] * (n_mc * n_c) + [(0, lam)] * n_k
    res = linprog(c, A_ub=a_ub, b_ub=np.zeros(n_k), A_eq=a_eq, b_eq=np.ones(n_mc), bounds=bounds, method="highs")
    assert res.status == 0, res.message
    return float(-res.fun)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--load", type=float, default=5.0)
    ap.add_argument("--episode-len", type=int, default=200)
    ap.add_argument("--fading", default="none", choices=["none", "rayleigh"])
    ap.add_argument("--n-mc", type=int, default=200, help="sampled channel states per regime (rayleigh)")
    ap.add_argument("--topos", nargs="*", default=None)
    a = ap.parse_args()
    args = Namespace(config="configs/qh_ctde.yaml", episode_len=a.episode_len, fading="none", fading_rho=0.0)
    out = {}
    for tfile, topos in (("configs/topologies_random.yaml", [f"L{i:02d}" for i in range(20)]),
                         (None, ["T1", "T5", "T6"])):
        registry = get_registry(tfile) if tfile else get_registry()
        for t in topos:
            if a.topos and t not in a.topos:
                continue
            env = make_oracle_env(args, registry.get(t), a.load)
            env.reset(seed=0)
            n_harsh = max(0, a.episode_len - env.harsh_start_step) if env.harsh_mode_enabled else 0
            f = (lambda e, h, l: u_rate_rayleigh(e, h, l, a.n_mc)) if a.fading == "rayleigh" else u_rate
            u0 = f(env, False, a.load)
            u1 = f(env, True, a.load) if n_harsh else u0
            out[t] = {"U_ep": (a.episode_len - n_harsh) * u0 + n_harsh * u1, "U_normal": u0, "U_harsh": u1,
                      "n_harsh": n_harsh, "n_sta": int(sum(len(s) for s in env.topo.sta_positions))}
            print(t, {k: round(v, 2) if isinstance(v, float) else v for k, v in out[t].items()})
    name = "e0_upper_bound.json" if a.fading == "none" else f"e0_upper_bound_{a.fading}.json"
    Path("experiments", name).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
