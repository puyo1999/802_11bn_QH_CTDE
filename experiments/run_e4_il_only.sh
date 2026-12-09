#!/usr/bin/env bash
# Paper 4 E4 (reduced ablation, user decision 2026-12-09): imitation only. The PPO actor loss and entropy bonus
# are removed (--ppo-coef 0) and the imitation weight stays at 1 for the whole run (--teacher-decay 1e9), so the
# student is trained by behavior cloning (20 teacher episodes) followed by DAgger-style relabelling of its own
# states. Everything else matches the E2 stage-2 distillation runs: S1 (no fading), load 5, genie MCS, periodic
# LP teacher lp_clock (P = 20) with ClockObs, 1000 episodes, topologies L01 L03 L08 L17, seed 0.
python experiments/oracle_gap.py --topology-file configs/topologies_random.yaml --topos ${TOPOS:-L01 L03 L08 L17} --loads 5 \
  --seeds ${SEEDS:-1} --mcs genie --episodes 1000 --episodes-per-update 4 --workers 4 --lp-period 20 --clock-period 20 \
  --learners mappo --teacher lp_clock --teacher-coef 1.0 --teacher-decay 1e9 --ppo-coef 0 \
  --bc-episodes 20 --bc-epochs 20 --out experiments/oracle_gap_results_e4_il_only
