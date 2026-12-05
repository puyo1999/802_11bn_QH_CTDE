---
name: paper-experiment
description: 이 저장소(802_11bn_QH_CTDE)에서 논문용 실험을 설계·실행·재개하고, 결과 숫자를 결과 파일과 대조해 원고(paper/, paper2/, paper3/ main.tex)에 반영할 때 쓴다. 긴 실험(experiments/cellular_learn.py, oracle_gap.py 등)을 백그라운드로 돌리거나 멈춘 실험을 이어서 돌릴 때, 본문 숫자·신뢰구간을 쓰거나 검증할 때, paper3 초록·결론·Results를 고칠 때, 커밋·푸시·PR을 할 때 사용한다.
---

# paper-experiment

논문 실험과 원고 작업의 세 가지 절차: (1) 실험 실행과 재개, (2) 결과 숫자 대조, (3) 원고 규칙.
사용자에게 하는 설명은 모두 한국어로 한다.

## 0. 실험 전에

- 서두르지 않는다. 코드를 쓰기 전에 가설, 비교 대상(같은 드롭·같은 시드의 쌍비교가 되는지), 교란 요인,
  필요한 드롭 수와 예상 소요 시간을 먼저 정리하고 사용자에게 알린다.
- 새 변형은 작은 스모크 테스트(에피소드 2~8개, 임시 출력 폴더)로 먼저 돌려 본다. 캐시 폴더
  (`experiments/cellular_results/learn_jobs/`, `e5_refs/` 등)를 오염시키지 않도록 `cl.OUT`을 스크래치 경로로 바꾼다.
- 새 보상·관측 정의는 독립 계산으로 검증한다(예: 차분 보상은 시뮬레이터를 deepcopy 해 해당 셀을 끈 결과와 비교,
  전송 중인 에이전트에서 확인 — 침묵한 에이전트는 0 = 0이라 검증이 안 된다).

## 1. 실험 실행과 재개 (Windows)

- Python은 항상 `.venv\Scripts\python.exe`를 쓴다(시스템 Python에는 scipy가 없다).
- 실행은 `.cmd` 파일로 감싸고, 그 파일은 **CRLF 줄바꿈**으로 저장한다(LF면 `goto` 라벨이 깨진다).
  `-u`와 로그 리다이렉트를 넣는다:
  ```
  .venv\Scripts\python.exe -u experiments\cellular_learn.py e5c --drops 3 --long-episodes 1000 --workers 4 --gamma 0 > experiments\cellular_results\e5c.log 2>&1
  ```
- 세션이 끝나도 살아 있도록 WMI로 띄운다(PowerShell):
  ```powershell
  Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{CommandLine = 'cmd.exe /c "<절대경로>\run_xxx.cmd"'; CurrentDirectory = '<저장소 절대경로>'}
  ```
  ReturnValue 0과 python 프로세스 수(워커 4개 + 메인)를 확인하고, 1분 뒤 로그의 `[progress]` 줄을 본다.
- 작업 단위 결과는 캐시(`learn_jobs/*.json`, `*_refs/`)에 저장되므로, 멈추면 같은 `.cmd`를 다시 실행하면 이어서 돈다.
  재시작 직후 로그에 완료 개수가 몇 초 만에 다시 찍히면 캐시를 읽은 것이다.
- 감시: 백그라운드 Bash 루프로 결과 JSON 생성(FINISHED) 또는 python 프로세스 소멸(STOPPED)을 2분 간격으로 확인한다.
  알림이 오면 반드시 로그 끝과 결과 파일을 직접 확인한다(감시 작업의 종료 코드만 믿지 않는다).
- 멈춘 원인 확인: 로그 마지막 수정 시각과 시스템 이벤트를 본다.
  ```powershell
  Get-WinEvent -FilterHashtable @{LogName='System'; Id=42,1,107,1074,6008,41; StartTime=(Get-Date).AddDays(-2)}
  ```
  1074(전원 끄기), 42/107(절전/복귀)이면 사용자에게 알린다. 이 PC는 새벽에 SYSTEM 계정으로 전원이 꺼진 적이 있다
  (2026-12-02 04:30, 12-04 00:31, 02:56). 긴 실험 전에는 keep-awake를 요청하고, 전원 설정과 야간 자동 종료 여부를
  사용자에게 확인하게 한다.
- 순차 실행이 필요하면 대기용 `.cmd`가 앞 실험 로그의 마지막 줄(`findstr`)을 기다렸다가 다음 실험을 시작하게 한다.

## 2. 결과 숫자 대조

- 본문의 모든 숫자는 결과 파일(JSON/CSV)에서 다시 계산해 확인한다. 기억이나 로그 요약표의 반올림 값을 옮기지 않는다.
- 실험마다 통계 스크립트(`experiments/cellular_results/eNN_stats.py`)를 만들어 커밋하고 `eNN_stats.json`으로 저장한다:
  - 같은 드롭끼리의 쌍비교 차이, t 기반 95% 신뢰구간(`scipy.stats.t.ppf(0.975, n-1) * s / sqrt(n)`), 필요하면 t 값.
  - 기준값(예: causal greedy)이 이전 실험과 정확히 같은지(차이 0) 확인하는 항목을 넣는다.
  - 같은 시드로 재학습한 경우 이전 결과와 차이가 0.00인지 확인한다(재현성).
- 원고에 쓰기 직전에 **소수 셋째 자리까지** 다시 출력해 반올림 경계를 확인한다. x.x5 근처 값이 흔히 틀린다
  (실제 사례: 0.349 → 0.3, ±1.047 → ±1.0, −0.347 → −0.3을 각각 0.4, ±1.1, −0.4로 잘못 씀).
- 범위("6.6 to 8.5")와 비율("about one eighth")도 계산으로 확인한다.
- 드롭 수가 적은 비교(n = 3)는 신뢰구간이 넓다는 점을 본문이나 한계 절에 밝힌다.
- 그림은 PNG와 PDF를 둘 다 저장한다.

## 3. 원고 규칙 (paper3 중심)

- 실험 결과가 나오면 해당 논문의 main.tex Results 절을 공저자로서 직접 작성·수정한다.
- **초록과 결론은 작성 세션(브랜치 `claude/paper3-writing-*`)의 원문을 유지한다.** 남겨 둔 `\todo{...}` 자리만 채우고,
  그 외 수정이 필요하면 먼저 사용자에게 묻는다. 병합 충돌이 나면 작성 세션 쪽 문장을 기준으로 하고 내 수정만 얹는다.
- 초록은 IEEE Access 제한 250단어 이내. 고친 뒤 단어 수를 센다(`wc -w`).
- 결론의 적용 범위를 명시한다(예: "full information adds less than one point"는 C = 3에서만 성립 → "for three cells").
- 숫자 스타일: 범위는 `17.4--17.7`, 신뢰구간은 `($\pm 0.6$, $t = -0.9$)`, 퍼센트는 `\%`.
- 참고문헌은 1차 출처로 확인한 항목만 `% verified:` 주석과 함께 넣는다. 동반 논문(paper1)은 아직 투고 전이라
  `@unpublished{kim2026oracle}`(note: Unpublished manuscript)로 인용한다. 투고하거나 arXiv에 올리면 note를 바꾼다.
- LaTeX는 이 PC에 없다. 컴파일 확인이 안 됐다는 점을 보고에 적는다.

## 4. 커밋·푸시·PR

- 작업 단위로 커밋하되 **푸시는 모아 두었다가** 실험 묶음과 원고 반영이 끝났을 때 한 번에 한다.
  미푸시 커밋 목록(`git log --oneline origin/<branch>..HEAD`)을 사용자에게 알린다.
- 푸시 전에 대상 PR이 이미 병합됐는지 확인한다(`gh pr view <n> --json state`). 병합됐으면 새 PR이 필요하다.
- 결과 JSON, 통계 스크립트, 기준값 캐시(`*_refs/`), 실행 `.cmd`는 커밋한다. 로그(`*.log`), `debug_*` 폴더는 커밋하지 않는다.
- 커밋 메시지는 영어로, 무엇을 왜 바꿨는지 쓴다.
