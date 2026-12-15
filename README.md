# Attention-DRLCA: Attention-based Fusion for IEEE 802.11bn Channel Access Optimization

> **논문 확장 실험 코드**  
> Yan et al. (2025) *"Multi-Agent Reinforcement Learning-Based Channel Access Optimization for IEEE 802.11bn"* (TGCN)에서  
> FC Fusion Network를 **Self-Attention Fusion**으로 교체한 Attention-DRLCA 구현

---

## 프로젝트 구조

```
attention_drlca/
├── src/
│   ├── envs/
│   │   ├── obss_env.py          # IEEE 802.11bn OBSS Gymnasium 환경
│   │   └── topology.py          # 토폴로지 생성 (fixed 6종 + random)
│   ├── networks/
│   │   ├── fusion_fc.py         # 기존 FC Fusion (baseline)
│   │   ├── fusion_attention.py  # Self-Attention Fusion (제안)
│   │   └── ddqn.py              # LSTM + DDQN Decision Network
│   ├── agents/
│   │   ├── drlca_agent.py       # 기존 DRLCA agent (FC fusion)
│   │   └── attn_drlca_agent.py  # Attention-DRLCA agent (제안)
│   └── utils/
│       ├── replay_buffer.py     # Experience Memory
│       ├── metrics.py           # d95, THP, PER 계산
│       └── logger.py            # WandB / TensorBoard 로거
├── configs/
│   ├── base.yaml                # 공통 하이퍼파라미터
│   ├── drlca_fc.yaml            # Baseline 실험 설정
│   └── drlca_attn.yaml          # Attention 실험 설정
├── experiments/
│   ├── train.py                 # 학습 진입점
│   ├── evaluate.py              # 평가 / cross-topology test
│   └── ablation.py              # Ablation study
├── scripts/
│   ├── run_baseline.sh
│   └── run_attention.sh
├── tests/
│   ├── test_env.py
│   └── test_networks.py
└── docs/
    └── experiment_design.md     # 실험 설계 문서
```

---

## 빠른 시작

```bash
# 1. 환경 설치
pip install -r requirements.txt

# 2. Baseline (FC Fusion) 학습
python experiments/train.py --config configs/drlca_fc.yaml

# 3. Attention-DRLCA 학습
python experiments/train.py --config configs/drlca_attn.yaml

# ① 제안 기법 (Quantized-Hybrid CTDE & Q-MAPPO) 가치 믹서 학습
python experiments/train_ctde.py --config configs/qh_ctde.yaml

# ② 대조 베이스라인 1 (Attention-DRLCA) 학습
python experiments/train_ctde.py --config configs/drlca_attn.yaml

# 4. 평가 (cross-topology)
python experiments/evaluate.py --config configs/drlca_attn.yaml --checkpoint runs/attn/best.pt

# 5. Ablation
python experiments/ablation.py --config configs/drlca_attn.yaml
```

### Configuration-first CTDE 실행 경로

고정 토폴로지와 환경 파라미터는 이제 `configs/topologies.yaml` 및 YAML 설정으로
분리되어 있습니다. `T3`, `T6`의 `shared_sta_groups`는 중첩 커버리지 STA를 명시하며,
Classical CTDE는 환경이 반환한 관측값에서 local/global 차원을 검증합니다.

```bash
# 양자 계층 없이 classical CTDE 계약/학습 루프 검증
python experiments/train_classical_ctde.py --config configs/classical_ctde.yaml --topology T3
```

`qml.qnode`는 이 classical 경로가 재현 가능하게 검증된 후 encoder 계층에만 추가합니다.
---

## 🚀 다중 사용자 스케줄링 실험 가이드 ($K=4$)

Wi-Fi 8(802.11bn) 표준 사양에 맞춘 AP당 4인용 다중 사용자 환경($K=4$)에서 제안 기법(QH-CTDE) 및 베이스라인 모델들을 공정하게 비교 학습하기 위한 설정 및 구동 가이드입니다.

### 1. 핵심 환경 및 네트워크 차원 정의
다중 사용자 스케줄링 활성화에 따라 환경의 상태 공간(Observation Space)과 행동 공간(Action Space) 규격이 다음과 같이 확장되었습니다.
* **State Dimension (`state_dim`):** `9` (기존 싱글 STA 전용 4차원에서 다중 사용자 징후 및 DSM 스위칭 지표가 결합되어 **9차원**으로 확장)
* **Action Shape (`action_shape`):** `[9, 16]` (Contention Window 제어 후보 9개 $\times$ MCS 레벨 인덱스 16개)

### 2. 실험 실행 명령어

제안 알고리즘 및 베이스라인을 동일한 $K=4$ 환경(`mode: "qh"`)에서 실행하려면 위 "빠른 시작"의 ①, ② 명령을 순서대로 수행합니다.

---

## Oracle gap 실험 (env v2, mute 행동 + 정확 oracle)

`env.allow_mute: true` 이면 각 AP의 STA 분기에 인덱스 `K`(= mute, 이번 슬롯 전송 안 함)가 추가되어
학습 정책이 Co-TDMA / Co-SR 선택을 표현할 수 있다 (`configs/qh_ctde_mute.yaml`). 기본값은 false 로,
기존 `qh_ctde.yaml` 결과와 동일하다.

`src/training/baseline_policies.py` 의 기준 정책:

| 이름 | 설명 |
|---|---|
| `exact_oracle` | 모든 (STA \| mute) 조합과 링크별 최적 MCS 를 전수 탐색하는 슬롯 단위 정확 최적해 (다음 도착까지 아는 genie). **상한** |
| `co_tdma` | 한 슬롯에 한 AP 만 라운드 로빈 전송 |
| `oracle` | 모든 AP 동시 전송 전제에서 MCS 만 최적화하는 휴리스틱. **상한이 아님** |
| `random`, `greedy`, `round_robin` | 무작위 / 최대 큐 + ARF / 순환 + ARF |

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python experiments/oracle_gap.py --learners mappo central   # 기준 정책 + 0-bit MAPPO / ∞-bit CentralPPO vs exact oracle
.venv/bin/python experiments/oracle_gap.py --quick                    # 스모크 테스트
```

결과는 `experiments/oracle_gap_results_envv2/` 에 저장된다. `experiments/oracle_gap_results/` 는 이전
mod1 환경 기준 결과(v1/v2)로, 참고용으로 남겨 둔다.

---

## Paper 4 reproduction

*The Teacher's Model, Not Decentralization, Limits Learned Multi-AP Coordination in IEEE 802.11bn*
(P. Kim and T. Kim). Code archive: Zenodo, DOI [10.5281/zenodo.25242999](https://doi.org/10.5281/zenodo.25242999)
(release `paper4-v1.2`; first release `paper4-v1.0`: [10.5281/zenodo.25128421](https://doi.org/10.5281/zenodo.25128421)); the experiments added after v1.0 (Sections VII-E/F, the delay, epsilon and RL-setting
checks, and the LP teacher under the students' link adaptation) are in release `paper4-v1.1` and later of branch
`claude/paper4-lp-distill`; this reproduction section is in `paper4-v1.2`.

**Environment.** Python 3.10+, PyTorch 2.2+, SciPy, NumPy, Matplotlib (`pip install -r requirements.txt`); CPU only.
Every command runs from the repository root. Learning jobs take 5 to 8 minutes each on one CPU core; `--workers`
sets the number of parallel jobs. Finished jobs are cached as JSON files, so an interrupted run resumes.

**Seeds and settings.** Scenario S1 has no fading, S3 i.i.d. Rayleigh fading per slot, S4 a 5 m displacement of every
STA after training. Load lambda = 5, episodes of 200 slots, LP cycle P = 20, 1000 training episodes. Random topologies:
`configs/topologies_random.yaml`, generated by `python experiments/make_random_topologies.py` (design seed 2026 for R000-R199, 2027 for L00-L19); fixed topologies T1, T5, T6:
`configs/topologies.yaml`. Training seeds 0-1 on L00-L19 and 0-4 on T1, T5, T6; the evaluation episode of training
seed s uses seed 10000 + s, and the ten-episode checks add the seeds 30000 + 100 s + j, j = 1..9. In S1 the
teacher references are reported under the students' genie link adaptation (`TEACHER=genie`, see below).

| Manuscript item | Command | Output |
|---|---|---|
| Fig. 1 (topologies) | `python experiments/plot_topologies.py paper4/figures` | `topologies.pdf` |
| Fig. 2, headroom of R000-R199 | `bash experiments/run_random_topology.sh`, then `python experiments/headroom_model.py` and `python experiments/plot_headroom_paper4.py paper4/figures` | `oracle_gap_results_random_stage1/`, `headroom_model_records.json`, `fig_random_headroom.pdf` |
| Table: learners trained by RL alone vs exact oracle | `bash experiments/run_random_stage2_split.sh L00 L01 ... L19`, then `python experiments/analyze_random_topology.py` | `oracle_gap_results_random_stage2/` |
| U (E1), S1 and S3 | `python experiments/e0_upper_bound.py` and `python experiments/e0_upper_bound.py --fading rayleigh` | `e0_upper_bound.json`, `e0_upper_bound_rayleigh.json` |
| E2 students on L00-L19 (imitation only, MAPPO and centralized) | `TOPOS="L00 ... L19" SEEDS=2 bash experiments/run_e4_il_only.sh`; `bash experiments/run_e4_il_central_fixed.sh` | `oracle_gap_results_e4_il_only/`, `oracle_gap_results_e4_il_central/` |
| E2 RL-regularized distillation and RL only | `bash experiments/run_e2_stage2_random.sh` (the message student of its last line is not used) | `oracle_gap_results_e2c_random_lp/`, `oracle_gap_results_e2c_random_rl_mappo/` |
| LP teacher under the students' link adaptation (S1) | `python experiments/teacher_genie_s1.py` | `teacher_genie_s1.json` |
| Table of E2, H1-H3, gap decomposition | `TEACHER=genie E2SET=il E2REF=U python experiments/e2_paper_stats.py experiments/e4_il_only_stats_genie.txt` | `e4_il_only_stats_genie.txt` |
| Fig. 3 (kappa and F per topology) | `python experiments/plot_e2_kappa_fidelity.py paper4/figures` | `e2_kappa_fidelity.pdf` |
| Fixed topologies T1, T5, T6 | `bash experiments/run_e4_il_central_fixed.sh`, `bash experiments/run_e2_stage1_clock.sh`, then `TEACHER=genie python experiments/e4_il_fixed_summary.py experiments/e4_il_fixed_genie.txt` | `e4_il_fixed_genie.txt` |
| S3 (RQ3) | `bash experiments/run_e4_il_s3_s4.sh` (S3 and S4, imitation only), `bash experiments/run_e3_rayleigh.sh` (RL-regularized, control, RL only), then `E2SET=e3il python experiments/e2_paper_stats.py experiments/e4_il_rayleigh_stats.txt` | `e4_il_rayleigh_stats.txt` |
| S4 (RQ3) | `bash experiments/run_e4_il_s3_s4.sh`, `bash experiments/run_e3_mobility.sh` | `e4_il_mobility5.txt` |
| Channel-adaptive teacher in S3 | `python experiments/extension_checks.py adapt --workers 4` | `extension_checks/adapt/` |
| Checks: teacher variants, MaxWeight, 2-AP teacher, clock perturbations, RL-term configurations | `python experiments/review_checks.py teacher`, `... student`, `... pair`, `... rlvar` (each `--workers 4`), `python experiments/teacher_genie_checks.py`, `python experiments/genie_rebase_checks.py`, then `TEACHER=genie python experiments/review_checks_summary.py > experiments/review_checks_summary_genie.txt` | `review_checks_summary_genie.txt` |
| Checks: delay, P-students, RL-alone settings, S3 anchored PPO | `python experiments/extension_checks.py tdelay`, `... pstud`, `... rlsweep`, `... s3anchor` (each `--workers 4`), then `TEACHER=genie python experiments/extension_checks_summary.py > experiments/extension_checks_summary_genie.txt` | `extension_checks_summary_genie.txt` |
| Random actions at execution | `python experiments/epsilon_random.py run`, `python experiments/epsilon_random.py summary > experiments/epsilon_random_summary.txt` | `epsilon_random_summary.txt` |
| Disagreement analysis (why kappa exceeded 100 % with the plan MCS) | `python experiments/kappa_excess.py run`, `python experiments/kappa_excess.py summary` | `kappa_excess_summary.txt` |

All output files are under `experiments/`. The RL-alone settings are configurable:
`python experiments/extension_checks.py rlsweep --configs base "clip05:clip=0.5" "ep2000:episodes=2000"`; the same
PPO settings are exposed by `experiments/oracle_gap.py` (`--clip`, `--lr`, `--entropy-coef`, `--ppo-epochs`).

---

## 핵심 지표 (Wi-Fi 8 PAR)

| 지표 | 정의 | 목표 |
|------|------|------|
| `d95` | 95th-percentile latency | ↓ 25% vs CSMA/CA |
| `THP` | 정규화 처리량 | ≥ CSMA/CA |
| `PER` | MPDU 손실률 | ≤ CSMA/CA |

---

## 재현 환경

- Python 3.10+
- PyTorch 2.2+
- Gymnasium 0.29+
- CUDA 11.8+ (선택)
