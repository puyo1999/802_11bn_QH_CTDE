#!/usr/bin/env bash
# Paper 4 E2 stage 1: LP-teacher distillation on fixed topologies T1, T5, T6, load 5, seeds 0-2, genie (ideal) MCS.
# Training settings are the pre-fixed distillation settings (1000 episodes, teacher-coef 1.0, decay 0.5, BC 20x20).
# Every finished job is cached under <out>/jobs, so re-running resumes and --seeds 5 later adds seeds 3-4.
set -e
COMMON="--topos T1 T5 T6 --loads 5 --seeds ${SEEDS:-3} --mcs genie --episodes 1000 --episodes-per-update 4 --workers ${WORKERS:-4}"
DISTILL="--teacher lp --teacher-coef 1.0 --teacher-decay 0.5 --bc-episodes 20 --bc-epochs 20"
python experiments/oracle_gap.py $COMMON --learners central mappo $DISTILL --out experiments/oracle_gap_results_e2_lp
python experiments/oracle_gap.py $COMMON --learners mappo_msg --msg-bits 2 --msg-teacher-coef 1.0 $DISTILL --out experiments/oracle_gap_results_e2_lp_msg2
python experiments/oracle_gap.py $COMMON --learners mappo_msg --msg-bits 2 --teacher lp --out experiments/oracle_gap_results_e2_rl_msg2
