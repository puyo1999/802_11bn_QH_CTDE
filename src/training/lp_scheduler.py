"""
src/training/lp_scheduler.py
Model-based time-sharing schedulers derived from the fluid LP of experiments/headroom_model.py.

The LP uses the same knowledge as the headroom prediction H_hat: the link tables (signal, inter-AP
interference, overlap blocks) and the mean arrival rate per STA. It does not see the arrivals of the current
slot, unlike exact_oracle.

    max sum_k x_k  s.t.  x = sum_u p_u r(u),  sum_u p_u = 1,  p >= 0,  x_k <= lambda_k

u runs over every joint choice (STA or silence per AP) and r(u) is the per-slot delivery of u. The LP is
solved once per interference regime (normal / degraded), and again every `resolve_every` slots when the
arrival rates are estimated online.

Policies
  lp_ts : realizes p with a deficit counter over the support of p (credit_u += p_u every slot, transmit the
          u with the largest credit, credit_u -= 1). An AP whose target STA has an empty queue stays silent.
  lp_mw : in every slot, picks among the support of p the u that delivers the most from the current
          (pre-arrival) queues, ties broken by the deficit counter.
  lp_clock : periodic realization for a shared slot clock (TSF): p is rounded to integer counts over
          `period` slots (largest remainder), ordered once by a deficit counter, and slot t plays entry
          t mod period. The choice depends only on the slot phase, so APs that share the clock and the
          plan reproduce it without exchanging state. An AP whose target STA has an empty queue stays silent.

Model mismatch (robustness study, experiments/lp_robust.py)
  plan_env    : environment whose link tables the LP plans with (e.g. the topology before the STAs moved).
                Defaults to the evaluated environment.
  sigma_db    : log-normal measurement error of every planned signal and interference power, drawn once
                per episode from `meas_seed`. The evaluation always uses the true links.
  mcs_mode    : 'plan'    highest MCS decodable on the planned mean SINR minus `margin_db`;
                'outage'  MCS that maximizes the expected delivery under Rayleigh fading of every link
                          around the planned mean (Monte Carlo, `n_mc` draws);
                'csi'     the LP plans with 'outage' rates, and every slot the MCS and the queue-aware score
                          use the instantaneous channel `csi_delay` slots old (0 = current, a genie);
                'arf'     MCS is left to an ARF wrapper around the environment (src/envs/mcs_control.py),
                          the LP plans with 'plan' rates.
                'ergodic' plans with the expected delivery under i.i.d. Rayleigh fading of every link at the
                          MCS that the instantaneous SINR supports (Monte Carlo, `n_mc` draws); the MCS of each
                          transmission is left to the genie MCS wrapper of the evaluation (scenario S3).
                'olla'    closed loop: starts from 'plan', and every (joint choice, AP) keeps an MCS offset
                          that drops by one after a failed transmission and rises by one after OLLA_UP
                          successes (back to the plan at most). The corrected rates enter the queue-aware
                          score at once and the LP every `resolve_every` slots.
  lam         : the arrival rate the LP assumes (scalar or per-STA vector).
  lam_mode    : 'fixed' keeps `lam`; 'ewma' estimates the per-STA rate from observed arrivals with
                weight `ewma` per slot, starting from `lam`, and re-solves every `resolve_every` slots.
"""
from __future__ import annotations

import itertools

import numpy as np
from scipy.optimize import linprog

from src.training.oracle_policy import _flat, link_tables, prospective_harsh

SUPPORT_EPS = 1e-6
MCS_MODES = ("plan", "outage", "csi", "arf", "olla", "ergodic")
OLLA_UP = 10


def mean_link_tables(env, harsh: bool):
    """link_tables without small-scale fading (the mean channel an AP can measure)."""
    inter = env.interference
    saved = inter.fading_gain
    inter.fading_gain = None
    try:
        return link_tables(env, harsh)
    finally:
        inter.fading_gain = saved


def enumerate_combos(env) -> np.ndarray:
    n_real = [len(stas) for stas in env.topo.sta_positions]
    return np.array(list(itertools.product(*[[-1] + list(range(n)) for n in n_real])), dtype=np.int64)


def combo_rates(env, combos, signal, interference, blocks, margin_db: float = 0.0, fading=None):
    """Per-AP delivery (C, N) and MCS (C, N) of every combo at the highest MCS decodable on the given tables.

    fading: optional gain array [tx_ap, serving_ap, sta] applied on top of the tables (instantaneous CSI).
    """
    thresholds = np.asarray(env.mcs_table.sinr_thresholds)
    capacities = np.asarray(env.mcs_table.capacities, dtype=float)
    tx = combos >= 0
    sta = np.where(tx, combos, 0)
    rates = np.zeros(combos.shape)
    mcs = np.zeros(combos.shape, dtype=np.int64)
    for i in range(env.n_aps):
        s = sta[:, i]
        others = tx.copy()
        others[:, i] = False
        sig = signal[i, s] * (fading[i, i, s] if fading is not None else 1.0)
        inter = interference[:, i, s] * (fading[:, i, s] if fading is not None else 1.0)   # (N, C)
        interf = (inter.T * others).sum(axis=1) + env.interference.noise_mw
        sinr_db = 10.0 * np.log10(np.maximum(sig / interf, 1e-30)) - margin_db
        m = (sinr_db[:, None] >= thresholds[None, :]).sum(axis=1) - 1
        blocked = (blocks[:, i, s].T & others).any(axis=1)
        ok = tx[:, i] & ~blocked & (m >= 0)
        mcs[:, i] = np.where(ok, m, 0)
        rates[:, i] = np.where(ok, capacities[np.maximum(m, 0)], 0.0)
    return rates, mcs


def outage_rates(env, combos, signal, interference, blocks, n_mc: int, rng: np.random.Generator):
    """Expected delivery and its best MCS when every link has Rayleigh fading around the given means."""
    thresholds = np.asarray(env.mcs_table.sinr_thresholds)
    capacities = np.asarray(env.mcs_table.capacities, dtype=float)
    tx = combos >= 0
    sta = np.where(tx, combos, 0)
    rates = np.zeros(combos.shape)
    mcs = np.zeros(combos.shape, dtype=np.int64)
    for i in range(env.n_aps):
        s = sta[:, i]
        others = tx.copy()
        others[:, i] = False
        g_sig = rng.exponential(1.0, size=(1, n_mc))
        g_int = rng.exponential(1.0, size=(env.n_aps, 1, n_mc))
        inter = interference[:, i, s][:, :, None] * g_int * others.T[:, :, None]        # (N, C, S)
        sinr_db = 10.0 * np.log10(np.maximum(signal[i, s][:, None] * g_sig
                                             / (inter.sum(axis=0) + env.interference.noise_mw), 1e-30))
        success = (sinr_db[:, :, None] >= thresholds[None, None, :]).mean(axis=1)      # (C, M)
        goodput = success * capacities[None, :]
        best = goodput.argmax(axis=1)
        blocked = (blocks[:, i, s].T & others).any(axis=1)
        ok = tx[:, i] & ~blocked
        mcs[:, i] = np.where(ok, best, 0)
        rates[:, i] = np.where(ok, goodput[np.arange(len(combos)), best], 0.0)
    return rates, mcs


def ergodic_rates(env, combos, signal, interference, blocks, n_mc: int, rng: np.random.Generator):
    """Expected per-AP delivery (C, N) under i.i.d. Rayleigh power gains Exp(1) on every link, each draw at the
    highest MCS that its instantaneous SINR supports (genie MCS). The returned MCS is that of the mean channel."""
    shape = (env.n_aps, env.n_aps, signal.shape[1])
    total = np.zeros(combos.shape)
    for _ in range(n_mc):
        r, _ = combo_rates(env, combos, signal, interference, blocks, fading=rng.exponential(1.0, size=shape))
        total += r
    _, mcs = combo_rates(env, combos, signal, interference, blocks)
    return total / n_mc, mcs


def solve_time_sharing(combos: np.ndarray, rates: np.ndarray, lam: np.ndarray, n_real: list[int]) -> np.ndarray:
    """Optimal time-sharing vector p over the joint choices; lam holds one bound per real STA."""
    n_u = len(combos)
    offset = np.concatenate([[0], np.cumsum(n_real)])
    r = np.zeros((n_u, offset[-1]))
    for i, n in enumerate(n_real):
        for k in range(n):
            r[:, offset[i] + k] = np.where(combos[:, i] == k, rates[:, i], 0.0)
    n_k = r.shape[1]
    c = np.concatenate([np.zeros(n_u), -np.ones(n_k)])
    a_ub = np.hstack([-r.T, np.eye(n_k)])
    a_eq = np.concatenate([np.ones(n_u), np.zeros(n_k)])[None, :]
    bounds = [(0, None)] * n_u + [(0, float(l)) for l in lam]
    res = linprog(c, A_ub=a_ub, b_ub=np.zeros(n_k), A_eq=a_eq, b_eq=[1.0], bounds=bounds, method="highs")
    p = np.clip(res.x[:n_u], 0.0, None)
    return p / p.sum()


def clock_cycle(p: np.ndarray, period: int) -> np.ndarray:
    """Support-row index for every phase 0..period-1: counts by largest remainder, order by a deficit counter."""
    counts = np.floor(p * period).astype(int)
    rest = period - counts.sum()
    if rest > 0:
        counts[np.argsort(-(p * period - counts), kind="stable")[:rest]] += 1
    credit, left, cycle = np.zeros(len(p)), counts.astype(float), []
    share = counts / period
    for _ in range(period):
        credit += share
        row = int(np.argmax(np.where(left > 0, credit, -np.inf)))
        credit[row] -= 1.0
        left[row] -= 1
        cycle.append(row)
    return np.asarray(cycle)


class LPScheduler:
    def __init__(self, name: str, lam, *, plan_env=None, sigma_db: float = 0.0, meas_seed: int = 0,
                 mcs_mode: str = "plan", margin_db: float = 0.0, csi_delay: int = 0, n_mc: int = 256,
                 lam_mode: str = "fixed", ewma: float = 0.05, resolve_every: int = 20, period: int = 20):
        if name not in ("lp_ts", "lp_mw", "lp_clock"):
            raise ValueError(name)
        if mcs_mode not in MCS_MODES:
            raise ValueError(mcs_mode)
        if lam_mode not in ("fixed", "ewma"):
            raise ValueError(lam_mode)
        self.name, self.lam0 = name, lam
        self.plan_env, self.sigma_db, self.meas_seed = plan_env, sigma_db, meas_seed
        self.mcs_mode, self.margin_db, self.csi_delay, self.n_mc = mcs_mode, margin_db, csi_delay, n_mc
        self.lam_mode, self.ewma, self.resolve_every = lam_mode, ewma, resolve_every
        self.period = period
        self.reset()

    def reset(self):
        self.tables: dict[bool, tuple] = {}   # harsh -> (combos, rates, mcs, signal, interference, blocks)
        self.plans: dict[bool, tuple] = {}    # harsh -> (support rows, p, credit)
        self.lam_hat = None
        self.slot = 0
        self.csi_history: list = []
        self.last = None                      # (env, queues before step, chosen STAs, row, harsh) for observe()
        self.offset: dict = {}                # olla: (harsh, row, ap) -> [offset, successes]
        self.cycles: dict = {}                # lp_clock: harsh -> support-row index of every slot phase
        self.dirty = False

    # ── planning ───────────────────────────────────────────────
    def _tables(self, env, harsh: bool):
        if harsh not in self.tables:
            src = self.plan_env if self.plan_env is not None else env
            signal, interference, blocks = mean_link_tables(src, harsh)
            if self.sigma_db > 0:
                rng = np.random.default_rng((self.meas_seed, int(harsh), 11))
                signal = signal * 10 ** (rng.normal(0.0, self.sigma_db, signal.shape) / 10)
                interference = interference * 10 ** (rng.normal(0.0, self.sigma_db, interference.shape) / 10)
            combos = enumerate_combos(env)
            if self.mcs_mode in ("outage", "csi"):
                rng = np.random.default_rng((self.meas_seed, int(harsh), 13))
                rates, mcs = outage_rates(env, combos, signal, interference, blocks, self.n_mc, rng)
            elif self.mcs_mode == "ergodic":
                rng = np.random.default_rng((self.meas_seed, int(harsh), 17))
                rates, mcs = ergodic_rates(env, combos, signal, interference, blocks, self.n_mc, rng)
            else:
                rates, mcs = combo_rates(env, combos, signal, interference, blocks, self.margin_db)
            self.tables[harsh] = (combos, rates, mcs, signal, interference, blocks)
        return self.tables[harsh]

    def _lam_vector(self, env) -> np.ndarray:
        n_real = [len(stas) for stas in env.topo.sta_positions]
        if self.lam_hat is None:
            lam = np.asarray(self.lam0, dtype=float)
            if lam.ndim == 0:
                lam = np.full((env.n_aps, env.k_stas), float(lam))
            self.lam_hat = lam.copy()
        return np.concatenate([self.lam_hat[i, :n] for i, n in enumerate(n_real)])

    def _plan(self, env, harsh: bool):
        periodic = self.slot > 0 and self.slot % self.resolve_every == 0
        resolve = periodic and (self.lam_mode == "ewma" or (self.mcs_mode == "olla" and self.dirty))
        if resolve:
            self.dirty = False
        if harsh not in self.plans or resolve:
            combos, rates, mcs, *_ = self._tables(env, harsh)
            n_real = [len(stas) for stas in env.topo.sta_positions]
            p = solve_time_sharing(combos, rates, self._lam_vector(env), n_real)
            support = np.flatnonzero(p > SUPPORT_EPS)
            self.plans[harsh] = (support, p[support], np.zeros(len(support)))
        return self.plans[harsh]

    # ── acting ─────────────────────────────────────────────────
    def act(self, env) -> np.ndarray:
        harsh = prospective_harsh(env)
        combos, rates, mcs, signal, interference, blocks = self._tables(env, harsh)
        support, p, credit = self._plan(env, harsh)
        cand, cand_rates, cand_mcs = combos[support], rates[support], mcs[support]
        if self.mcs_mode == "csi":
            gain = env.interference.fading_gain
            self.csi_history.append(None if gain is None else gain.copy())
            old = self.csi_history[max(0, len(self.csi_history) - 1 - self.csi_delay)]
            cand_rates, cand_mcs = combo_rates(env, cand, signal, interference, blocks, self.margin_db, fading=old)
        credit += p
        queues = env.queues()
        if self.name == "lp_clock":
            if harsh not in self.cycles or len(self.cycles[harsh][1]) != len(p) or not np.array_equal(self.cycles[harsh][1], p):
                self.cycles[harsh] = (clock_cycle(p, self.period), p.copy())
            row = int(self.cycles[harsh][0][self.slot % self.period])
        elif self.name == "lp_ts":
            row = int(np.argmax(credit))
        else:
            sta = np.where(cand >= 0, cand, 0)
            q = queues[np.arange(env.n_aps)[None, :], sta]
            served = np.where(cand >= 0, np.minimum(q, cand_rates), 0.0).sum(axis=1)
            best = np.flatnonzero(served >= served.max() - 1e-9)
            row = int(best[np.argmax(credit[best])])
        credit[row] -= 1.0
        stas = cand[row].copy()
        if self.name in ("lp_ts", "lp_clock"):
            stas[[i for i, s in enumerate(stas) if s >= 0 and queues[i, s] <= 0]] = -1
        self.last = (env, queues.copy(), stas.copy(), int(support[row]), harsh)
        self.slot += 1
        return _flat(env, stas.tolist(), cand_mcs[row].tolist())

    def observe(self, info: dict) -> None:
        """olla: MCS offsets from the outcome of each attempt; ewma: per-STA arrival estimate."""
        if self.last is None:
            return
        env, before, stas, grow, harsh = self.last
        if self.mcs_mode == "olla":
            self._olla(env, info, before, stas, grow, harsh)
        if self.lam_mode != "ewma":
            return
        after = env.queues()
        served = np.zeros_like(before)
        thp = info.get("thp", [])
        for i, s in enumerate(stas):
            if s >= 0 and i < len(thp):
                served[i, s] = float(thp[i])
        arrivals = np.clip(after - before + served, 0.0, None)
        self.lam_hat = (1 - self.ewma) * self.lam_hat + self.ewma * arrivals

    def _olla(self, env, info, before, stas, grow, harsh):
        combos, rates, mcs, *_ = self.tables[harsh]
        if not hasattr(self, "planned"):
            self.planned = {}
        capacities = np.asarray(env.mcs_table.capacities, dtype=float)
        thp = info.get("thp", [])
        for i, s in enumerate(stas):
            if s < 0 or before[i, s] <= 0 or i >= len(thp):
                continue
            key = (harsh, grow, i)
            plan = self.planned.setdefault(key, int(mcs[grow, i]))
            off, ok = self.offset.get(key, [0, 0])
            if float(thp[i]) > 0:
                ok += 1
                if ok >= OLLA_UP and off < 0:
                    off, ok = off + 1, 0
            else:
                off, ok = max(off - 1, -plan), 0
            self.offset[key] = [off, ok]
            m = plan + off
            new_rate = capacities[m]
            mcs[grow, i] = m
            if new_rate != rates[grow, i]:
                rates[grow, i] = new_rate
                self.dirty = True
