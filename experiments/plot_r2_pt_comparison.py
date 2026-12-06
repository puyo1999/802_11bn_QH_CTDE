"""R2 (Rayleigh, lambda=5): learners (treatment) vs LP schedulers (control), in % of exact oracle and pt gaps."""
import csv, glob, json, os, sys
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon

ROOT = sys.argv[1]
OUT = sys.argv[2]
R = os.path.join(ROOT, "experiments")
plt.rcParams["font.family"] = ["Malgun Gothic", "NanumGothic", "NanumSquareRound"]
plt.rcParams["axes.unicode_minus"] = False

learn = defaultdict(dict)
for path in glob.glob(os.path.join(R, "oracle_gap_results_random_r2_rayleigh", "jobs", "*.json")):
    for r in json.load(open(path))["rows"]:
        learn[(r["topology"], r["seed"])][r["policy"]] = r["throughput"]
lp = defaultdict(dict)
for r in csv.DictReader(open(os.path.join(R, "lp_robust_results", "lp_robust.csv"))):
    if r["axis"] == "fading" and r["cond"] == "rayleigh" and float(r["load"]) == 5.0:
        lp[(r["topology"], int(r["seed"]))][r["policy"]] = float(r["throughput"])
        lp[(r["topology"], int(r["seed"]))]["exact_oracle"] = float(r["exact_oracle"])
keys = sorted(k for k in learn if "exact_oracle" in learn[k] and k in lp)


def pct_learn(k, p):
    return 100 * learn[k][p] / learn[k]["exact_oracle"]


def pct_lp(k, p):
    return 100 * lp[k][p] / lp[k]["exact_oracle"]


learners = sorted({p for k in keys for p in learn[k] if "+" in p})
NAME = {"lp_csi0": "LP + genie MCS (csi0)", "lp_outage": "LP + outage MCS", "lp_arf": "LP + ARF",
        "co_tdma": "Co-TDMA"}


def lname(p):
    algo, rest = p.split("+")
    mcs, mode = rest.split("/")
    return f"{'MAPPO' if algo == 'mappo' else 'Central PPO'} + {mcs.upper() if mcs == 'arf' else 'genie'} ({mode})"


bars = []
for p in ["lp_csi0", "lp_outage", "lp_arf"]:
    bars.append((NAME[p], np.mean([pct_lp(k, p) for k in keys]), "control"))
bars.append(("Co-TDMA", np.mean([pct_learn(k, "co_tdma") for k in keys]), "ref"))
for p in learners:
    ks = [k for k in keys if p in learn[k]]
    bars.append((lname(p) + ("" if len(ks) == len(keys) else f"  [n={len(ks)}]"), np.mean([pct_learn(k, p) for k in ks]), "treat"))
bars.sort(key=lambda b: b[1])

MATCHED = {"arf": ["lp_arf", "lp_outage"], "genie": ["lp_csi0", "lp_outage"]}
rows = []
npairs = set()
for p in learners:
    mcs = p.split("+")[1].split("/")[0]
    ks = [k for k in keys if p in learn[k]]
    for ref in MATCHED[mcs]:
        a = np.array([pct_learn(k, p) for k in ks])
        b = np.array([pct_lp(k, ref) for k in ks])
        npairs.add(len(ks))
        d = a - b
        pv = wilcoxon(d).pvalue if len(d) > 1 and np.any(d != 0) else float("nan")
        verdict = ("유의하게 낮음" if d.mean() < 0 else "유의하게 높음") if pv < 0.05 else "차이 불확실"
        rows.append([lname(p), NAME[ref], f"{a.mean():.1f}%", f"{b.mean():.1f}%", f"{d.mean():+.1f}pt",
                     f"{(d > 0).sum()}/{len(d)}", f"{pv:.4f}", verdict])

grows = []
for algo, mode in sorted({(p.split("+")[0], p.split("/")[1]) for p in learners}):
    g, a = f"{algo}+genie/{mode}", f"{algo}+arf/{mode}"
    ks = [k for k in keys if g in learn[k] and a in learn[k]]
    if not ks:
        continue
    gl = np.array([pct_learn(k, g) - pct_learn(k, a) for k in ks])
    glp = np.array([pct_lp(k, "lp_csi0") - pct_lp(k, "lp_arf") for k in ks])
    d = gl - glp
    pv = wilcoxon(d).pvalue if len(d) > 1 and np.any(d != 0) else float("nan")
    verdict = ("학습이 유의하게 작음" if d.mean() < 0 else "학습이 유의하게 큼") if pv < 0.05 else "차이 불확실"
    grows.append([f"{'MAPPO' if algo == 'mappo' else 'Central PPO'} ({mode})", f"{gl.mean():+.1f}pt", f"{glp.mean():+.1f}pt",
                  f"{d.mean():+.1f}pt", f"{(d > 0).sum()}/{len(d)}", f"{pv:.4f}", verdict])
ng = max(len(grows), 1)

C = {"control": "#257de0", "treat": "#f47230", "ref": "#9c9c9c"}
nb, nr = len(bars), len(rows)
fig = plt.figure(figsize=(13, 4.6 + 0.42 * nb + 0.36 * (nr + ng)))
gs = fig.add_gridspec(3, 1, height_ratios=[0.42 * nb + 0.9, 0.36 * nr + 0.6, 0.36 * ng + 1.9], hspace=0.32)
ax = fig.add_subplot(gs[0])
y = np.arange(len(bars))
ax.barh(y, [b[1] for b in bars], color=[C[b[2]] for b in bars], height=0.62)
for i, b in enumerate(bars):
    ax.text(b[1] + 0.8, i, f"{b[1]:.1f}%", va="center", fontsize=10, color="#191919")
ax.set_yticks(y, [b[0] for b in bars], fontsize=10)
ax.set_xlim(0, 10 * np.ceil(max(b[1] for b in bars) / 10 + 0.5))
ax.axvline(100, color="#666")
ax.set_xlabel("처리량 (같은 에피소드의 exact oracle 대비 %, 12쌍 평균: 토폴로지 4개 × seed 3개)")
ax.grid(axis="x", color="#e5e5e5")
ax.set_axisbelow(True)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=C["control"], label="대조군: LP 스케줄러"),
                   Patch(color=C["treat"], label="비교군: 학습 정책\n · MAPPO: MARL (AP별 actor가 로컬 관측만으로 실행,\n   중앙 critic은 학습 때만 사용 = CTDE)\n · Central PPO: 중앙 단일 에이전트\n   (actor 하나가 모든 AP 관측으로 공동 행동 결정)"),
                   Patch(color=C["ref"], label="참고: Co-TDMA")], loc="lower left", bbox_to_anchor=(1.01, 0.0), frameon=False, fontsize=9.5)
ax.set_title("(a) 정책별 처리량 — Rayleigh 페이딩, λ = 5, L01·L08·L14·L17", loc="left", fontsize=12)

ax2 = fig.add_subplot(gs[1])
ax2.axis("off")
head = ["비교군 (학습)", "대조군 (LP)", "비교군", "대조군", "차이 (pt)", "비교군 우세", "p 값", "해석"]
t = ax2.table(cellText=rows, colLabels=head, loc="upper center", cellLoc="center",
              colWidths=[0.22, 0.17, 0.07, 0.07, 0.09, 0.09, 0.08, 0.12])
t.auto_set_font_size(False)
t.set_fontsize(9.5)
t.scale(1, 1.55)
for (r, c), cell in t.get_celld().items():
    cell.set_edgecolor("#d0d0d0")
    if r == 0:
        cell.set_facecolor("#f0f0f0")
        cell.set_text_props(weight="bold")
    elif c == 7 and "유의" in cell.get_text().get_text():
        cell.set_text_props(weight="bold")
ax2.set_title("(b) 비교군 - 대조군 차이 (같은 토폴로지·seed끼리 짝지어 비교, Wilcoxon 부호순위 검정)",
              loc="left", fontsize=12)
ax3 = fig.add_subplot(gs[2])
ax3.axis("off")
t3 = ax3.table(cellText=grows, colLabels=["학습 정책", "학습 이득", "LP 이득 (csi0 - ARF)", "학습 - LP", "학습 이득이 큰 쌍", "p 값", "해석"],
               loc="upper center", cellLoc="center", colWidths=[0.18, 0.11, 0.17, 0.1, 0.13, 0.08, 0.16])
t3.auto_set_font_size(False)
t3.set_fontsize(9.5)
t3.scale(1, 1.55)
for (r, c), cell in t3.get_celld().items():
    cell.set_edgecolor("#d0d0d0")
    if r == 0:
        cell.set_facecolor("#f0f0f0")
        cell.set_text_props(weight="bold")
ax3.set_title("(c) 링크 적응 개선 이득 (genie MCS - ARF): 학습 정책 vs LP, 같은 토폴로지·seed 쌍", loc="left", fontsize=12)
ax3.text(0, 0.0,
         "pt(퍼센트포인트) = 두 % 값의 단순 차이. 예: 비교군 27.1%, 대조군 41.1% → 27.1 - 41.1 = -14.0pt (oracle의 14%만큼 덜 보냄).\n"
         "비교군 우세 = 비교 쌍 중 학습 정책이 LP보다 높았던 쌍의 수.  p 값 < 0.05이면 차이가 우연이라고 보기 어려움 "
         "(12쌍에서 가능한 최소 p 약 0.0005, 4쌍이면 0.125라 유의성 판단 불가).\n"
         + ("[n=4] = genie는 MAPPO seed 0만 먼저 학습한 부분 결과(토폴로지 4개 × seed 1개). "
            "막대의 LP·Co-TDMA 값은 12쌍 평균, 표의 대조군 값은 같은 4쌍 평균.\n" if 4 in npairs else "") +
         "argmax = 학습 정책의 최빈 행동만 사용, sampled = 확률대로 샘플링.  대조군은 같은 링크 적응(ARF↔LP+ARF, genie↔LP+csi0)과 "
         "실현 가능한 최선 LP(outage) 두 가지.\n"
         "(c) 학습 이득 = 같은 학습 정책의 genie 결과 - ARF 결과, LP 이득 = LP+csi0 - LP+ARF. 학습 - LP < 0이면 학습 정책이 더 좋은 링크 적응을 LP만큼 처리량으로 바꾸지 못함.",
         transform=ax3.transAxes, fontsize=9, va="top", linespacing=1.6, color="#444")
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(OUT, f"r2_pt_comparison.{ext}"), dpi=200, bbox_inches="tight")
print("\n".join(" | ".join(r) for r in rows))
