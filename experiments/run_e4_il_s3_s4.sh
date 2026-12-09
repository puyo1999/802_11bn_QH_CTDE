#!/usr/bin/env bash
# Paper 4 (user decision 2026-12-09): imitation-only students (--ppo-coef 0, constant imitation weight,
# BC 20 episodes + DAgger relabelling, 1000 episodes) in scenarios S4 and S3, with the settings of
# run_e3_mobility.sh and the main configuration (--local-csi) of run_e3_rayleigh.sh.
IL="--learners mappo --teacher lp_clock --teacher-coef 1.0 --teacher-decay 1e9 --ppo-coef 0 --bc-episodes 20 --bc-epochs 20 --episodes 1000"
COMMON="--topology-file configs/topologies_random.yaml --loads 5 --mcs genie --episodes-per-update 4 --workers ${WORKERS:-4} --lp-period 20 --clock-period 20"
# S4: STAs move 5 m after training; L01 L03 L08 L17, seed 0
python experiments/oracle_gap.py $COMMON --topos L01 L03 L08 L17 --seeds 1 --shift 5 $IL --out experiments/oracle_gap_results_e4_il_mobility5
# S3: i.i.d. Rayleigh, ergodic LP teacher, own-link gain in the observation; L00-L19, seeds 0-1
python experiments/oracle_gap.py $COMMON --topos L00 L01 L02 L03 L04 L05 L06 L07 L08 L09 L10 L11 L12 L13 L14 L15 L16 L17 L18 L19 \
  --seeds 2 --fading rayleigh --lp-mcs-mode ergodic --local-csi $IL --out experiments/oracle_gap_results_e4_il_rayleigh_csi
