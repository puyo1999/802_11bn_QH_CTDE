#!/usr/bin/env bash
# Paper 4 E2 stage 2: periodic LP teacher (lp_clock, P = 20) + ClockObs on random topologies L00-L19, load 5,
# seeds 0-1 (design: 2 seeds), genie (ideal) MCS, same pre-fixed training settings as stage 1.
set -e
TOPOS="L00 L01 L02 L03 L04 L05 L06 L07 L08 L09 L10 L11 L12 L13 L14 L15 L16 L17 L18 L19"
COMMON="--topology-file configs/topologies_random.yaml --topos $TOPOS --loads 5 --seeds ${SEEDS:-2} --mcs genie --episodes 1000 --episodes-per-update 4 --workers ${WORKERS:-4} --lp-period 20 --clock-period 20"
DISTILL="--teacher lp_clock --teacher-coef 1.0 --teacher-decay 0.5 --bc-episodes 20 --bc-epochs 20"
python experiments/oracle_gap.py $COMMON --learners mappo central $DISTILL --out experiments/oracle_gap_results_e2c_random_lp
python experiments/oracle_gap.py $COMMON --learners mappo --teacher lp_clock --out experiments/oracle_gap_results_e2c_random_rl_mappo
python experiments/oracle_gap.py $COMMON --learners mappo_msg --msg-bits 2 --msg-teacher-coef 1.0 $DISTILL --out experiments/oracle_gap_results_e2c_random_lp_msg2
