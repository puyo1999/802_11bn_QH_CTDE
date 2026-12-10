#!/usr/bin/env bash
# Paper 4 (schedule 2026-12-10): imitation-only training (--ppo-coef 0, constant imitation weight, BC 20 episodes +
# DAgger relabelling, 1000 episodes), S1, load 5, genie MCS, teacher lp_clock P = 20 with ClockObs.
#  1) centralized student on the random topologies L00-L19, seeds 0-1 (gap decomposition, Delta_obs)
#  2) MAPPO and centralized students on the fixed topologies T1 T5 T6, seeds 0-4
IL="--teacher lp_clock --teacher-coef 1.0 --teacher-decay 1e9 --ppo-coef 0 --bc-episodes 20 --bc-epochs 20 --episodes 1000"
COMMON="--loads 5 --mcs genie --episodes-per-update 4 --workers ${WORKERS:-4} --lp-period 20 --clock-period 20"
python experiments/oracle_gap.py $COMMON --topology-file configs/topologies_random.yaml \
  --topos L00 L01 L02 L03 L04 L05 L06 L07 L08 L09 L10 L11 L12 L13 L14 L15 L16 L17 L18 L19 --seeds 2 \
  --learners central $IL --out experiments/oracle_gap_results_e4_il_central
python experiments/oracle_gap.py $COMMON --topos T1 T5 T6 --seeds 5 --learners mappo central $IL \
  --out experiments/oracle_gap_results_e4_il_fixed
