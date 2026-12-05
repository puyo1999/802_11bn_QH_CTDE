"""
src/training/lp_scheduler.py
Model-based time-sharing schedulers derived from the fluid LP of experiments/headroom_model.py.

The LP uses the same knowledge as the headroom prediction H_hat: the link tables (signal, inter-AP
interference, overlap blocks) and the mean arrival rate lambda per STA. It does not see the arrivals of
the current slot, unlike exact_oracle.

    max sum_k x_k  s.t.  x = sum_u p_u r(u),  sum_u p_u = 1,  p >= 0,  x_k <= lambda

u runs over every joint choice (STA or silence per AP) and r(u) is the saturated per-slot delivery of u
at the highest decodable MCS. The LP is solved once per interference regime (normal / degraded).

Policies
  lp_ts : realizes the time-sharing vector p with a deficit counter over the support of p
          (credit_u += p_u every slot, transmit the u with the largest credit, credit_u -= 1).
          An AP whose target STA has an empty queue stays silent. Queue-oblivious otherwise.
  lp_mw : in every slot, picks among the support of p the u that delivers the most from the current
          (pre-arrival) queues, ties broken by the deficit counter. Queue-aware, no genie.
"""
from __future__ import annotations

import itertools

import numpy as np
from scipy.optimize import linprog

from src.training.oracle_policy import _flat, link_tables, prospective_harsh

SUPPORT_EPS = 1e-6


def service_table(env, harsh: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """combos (C, N) with -1 = silent, saturated rates (C, N) in packets per slot, MCS (C, N)."""
    signal, interference, blocks = link_tables(env, harsh)
    thresholds = np.asarray(env.mcs_table.sinr_thresholds)
    capacities = np.asarray(env.mcs_table.capacities, dtype=float)
    n_real = [len(stas) for stas in env.topo.sta_positions]
    combos = np.array(list(itertools.product(*[[-1] + list(range(n)) for n in n_real])), dtype=np.int64)
    tx = combos >= 0
    sta = np.where(tx, combos, 0)
    rates = np.zeros(combos.shape)
    mcs = np.zeros(combos.shape, dtype=np.int64)
    for i in range(env.n_aps):
        s = sta[:, i]
        others = tx.copy()
        others[:, i] = False
        interf = (interference[:, i, s].T * others).sum(axis=1) + env.interference.noise_mw
        sinr_db = 10.0 * np.log10(np.maximum(signal[i, s] / interf, 1e-30))
        m = (sinr_db[:, None] >= thresholds[None, :]).sum(axis=1) - 1
        blocked = (blocks[:, i, s].T & others).any(axis=1)
        ok = tx[:, i] & ~blocked & (m >= 0)
        mcs[:, i] = np.where(ok, m, 0)
        rates[:, i] = np.where(ok, capacities[np.maximum(m, 0)], 0.0)
    return combos, rates, mcs


def solve_time_sharing(combos: np.ndarray, rates: np.ndarray, lam: float, n_real: list[int]) -> np.ndarray:
    """Optimal time-sharing vector p over the joint choices (the LP of the headroom model)."""
    n_u = len(combos)
    offset = np.concatenate([[0], np.cumsum(n_real)])
    r = np.zeros((n_u, offset[-1]))                      # per-STA service of every combo
    for i, n in enumerate(n_real):
        for k in range(n):
            r[:, offset[i] + k] = np.where(combos[:, i] == k, rates[:, i], 0.0)
    n_k = r.shape[1]
    c = np.concatenate([np.zeros(n_u), -np.ones(n_k)])
    a_ub = np.hstack([-r.T, np.eye(n_k)])
    a_eq = np.concatenate([np.ones(n_u), np.zeros(n_k)])[None, :]
    bounds = [(0, None)] * n_u + [(0, lam)] * n_k
    res = linprog(c, A_ub=a_ub, b_ub=np.zeros(n_k), A_eq=a_eq, b_eq=[1.0], bounds=bounds, method="highs")
    p = np.clip(res.x[:n_u], 0.0, None)
    return p / p.sum()


class LPScheduler:
    def __init__(self, name: str, lam: float):
        if name not in ("lp_ts", "lp_mw"):
            raise ValueError(name)
        self.name, self.lam = name, lam
        self.plans: dict[bool, tuple] = {}

    def _plan(self, env, harsh: bool):
        if harsh not in self.plans:
            combos, rates, mcs = service_table(env, harsh)
            n_real = [len(stas) for stas in env.topo.sta_positions]
            p = solve_time_sharing(combos, rates, self.lam, n_real)
            support = np.flatnonzero(p > SUPPORT_EPS)
            self.plans[harsh] = (combos[support], rates[support], mcs[support], p[support],
                                 np.zeros(len(support)))
        return self.plans[harsh]

    def act(self, env) -> np.ndarray:
        combos, rates, mcs, p, credit = self._plan(env, prospective_harsh(env))
        credit += p
        queues = env.queues()
        if self.name == "lp_ts":
            row = int(np.argmax(credit))
        else:
            sta = np.where(combos >= 0, combos, 0)
            q = queues[np.arange(env.n_aps)[None, :], sta]
            served = np.where(combos >= 0, np.minimum(q, rates), 0.0).sum(axis=1)
            best = np.flatnonzero(served >= served.max() - 1e-9)
            row = int(best[np.argmax(credit[best])])
        credit[row] -= 1.0
        stas = combos[row].copy()
        for i, s in enumerate(stas):
            if s >= 0 and queues[i, s] <= 0 and self.name == "lp_ts":
                stas[i] = -1
        return _flat(env, stas.tolist(), mcs[row].tolist())
