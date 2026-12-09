#!/usr/bin/env bash
# Paper 4 E3, scenario S4 (reduced pilot, user decision 2026-12-09): every STA moves 5 m in a random direction
# after training; the students and the periodic LP teacher's plan (lp_clock, P = 20) are kept from the original
# topology. Genie MCS for every policy, no fading, load 5, topologies L01 L03 L08 L17, seed 0,
# distillation 1000 episodes, no fine-tuning. Reference rows: U of the moved topology, the teacher re-planned on
# the moved topology (lp_clock20_fresh), and the exact oracle.
python experiments/oracle_gap.py --topology-file configs/topologies_random.yaml --topos L01 L03 L08 L17 --loads 5 \
  --seeds 1 --mcs genie --episodes 1000 --episodes-per-update 4 --workers 4 --lp-period 20 --clock-period 20 \
  --shift 5 --learners mappo --teacher lp_clock --teacher-coef 1.0 --teacher-decay 0.5 --bc-episodes 20 --bc-epochs 20 \
  --out experiments/oracle_gap_results_e3_mobility5
