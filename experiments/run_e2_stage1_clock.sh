#!/usr/bin/env bash
# Paper 4 E2 stage 1 with the periodic LP teacher (lp_clock, P = 20) and the slot phase in every observation
# (ClockObs, period 20 = shared TSF clock, 0 bits). Same topologies, seeds and training settings as run_e2_stage1.sh.
set -e
COMMON="--topos T1 T5 T6 --loads 5 --seeds ${SEEDS:-3} --mcs genie --episodes 1000 --episodes-per-update 4 --workers ${WORKERS:-4} --lp-period 20 --clock-period 20"
DISTILL="--teacher lp_clock --teacher-coef 1.0 --teacher-decay 0.5 --bc-episodes 20 --bc-epochs 20"
python experiments/oracle_gap.py $COMMON --learners central mappo $DISTILL --out experiments/oracle_gap_results_e2c_lp
python experiments/oracle_gap.py $COMMON --learners mappo_msg --msg-bits 2 --msg-teacher-coef 1.0 $DISTILL --out experiments/oracle_gap_results_e2c_lp_msg2
python experiments/oracle_gap.py $COMMON --learners mappo --teacher lp_clock --out experiments/oracle_gap_results_e2c_rl_mappo
