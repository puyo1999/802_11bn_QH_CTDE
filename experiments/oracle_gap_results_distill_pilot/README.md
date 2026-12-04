# Oracle-teacher distillation pilot (2026-12-04)

Central PPO with genie MCS, λ = 5, T5 and T6, 2 seeds, 400 PPO episodes, one 4-core cloud machine.

    COMMON="--learners central --mcs genie --loads 5.0 --topos T5 T6 --seeds 2 --episodes 400 --workers 4 --causal-oracle"
    python experiments/oracle_gap.py $COMMON --out .../base
    python experiments/oracle_gap.py $COMMON --bc-episodes 20 --teacher-coef 1.0 --teacher-decay 0.5 --out .../distill

Throughput as % of the exact (genie) oracle, mean over 2 seeds:

| Topology | Co-TDMA | Causal oracle | Central PPO argmax / sampled | + distillation argmax / sampled |
|---|---|---|---|---|
| T5 | 89 | 100 | 29 / 63 | 95 / 90 |
| T6 | 91 | 102 | 48 / 65 | 89 / 93 |

The distilled learner also sees 20 teacher episodes for behavior cloning and teacher labels during the
first half of PPO, so its budget is not equal to the baseline's. The causal oracle matches or exceeds the
genie oracle, because both maximize each slot greedily and neither is an episode-optimal policy.
