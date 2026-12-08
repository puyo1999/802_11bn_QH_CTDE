#!/usr/bin/env bash
# Paper 4 E3, scenario S3: i.i.d. Rayleigh block fading per slot, genie MCS for every policy (learners and
# baselines), random topologies L00-L19, load 5, 2 seeds. Teacher: periodic LP (lp_clock, P = 20) planned with the
# expected delivery under Rayleigh fading (--lp-mcs-mode ergodic). U: experiments/e0_upper_bound_rayleigh.json.
#   (B) main : students observe the instantaneous gain of their own links (--local-csi);
#              distillation (1000 episodes) followed by RL fine-tuning (1000 episodes, imitation off)
#   (A) control: same without --local-csi on L01 L03 L08 L17 (4 topologies)
#   RL only : MAPPO with --local-csi trained by RL alone for 2000 episodes (same total budget as (B))
set -e
ALL="L00 L01 L02 L03 L04 L05 L06 L07 L08 L09 L10 L11 L12 L13 L14 L15 L16 L17 L18 L19"
COMMON="--topology-file configs/topologies_random.yaml --loads 5 --seeds ${SEEDS:-2} --mcs genie --episodes-per-update 4 --workers ${WORKERS:-4} --lp-period 20 --clock-period 20 --fading rayleigh --lp-mcs-mode ergodic"
DISTILL="--teacher lp_clock --teacher-coef 1.0 --teacher-decay 0.5 --bc-episodes 20 --bc-epochs 20 --episodes 1000 --finetune-episodes 1000"
python experiments/oracle_gap.py $COMMON --topos $ALL --learners mappo $DISTILL --local-csi --out experiments/oracle_gap_results_e3_rayleigh_csi
python experiments/oracle_gap.py $COMMON --topos L01 L03 L08 L17 --learners mappo $DISTILL --out experiments/oracle_gap_results_e3_rayleigh_nocsi
python experiments/oracle_gap.py $COMMON --topos $ALL --learners mappo --teacher lp_clock --episodes 2000 --local-csi --out experiments/oracle_gap_results_e3_rayleigh_rl_csi
