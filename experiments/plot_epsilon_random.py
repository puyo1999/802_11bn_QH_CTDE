"""Fig.: kappa under eps-random actions at execution (epsilon_random.py). usage: python experiments/plot_epsilon_random.py OUTDIR"""
import json
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paper4_style as S  # noqa: E402
from epsilon_random import EPS, OUT, TOPOS  # noqa: E402

S.apply()
R = {t: json.load(open(os.path.join(OUT, f"{t}.json"))) for t in TOPOS}
x = 100 * np.array(EPS)
fig, ax = plt.subplots(figsize=(3.4, 2.4))
for key, lab, col, mk, ls in (("student", "Distilled MAPPO student + $\\varepsilon$", S.OKABE_ITO["blue"], "o", "-"),
                              ("teacher", "Periodic LP teacher + $\\varepsilon$", S.OKABE_ITO["orange"], "s", "--")):
    k = np.array([[100 * np.sum(R[t][f"{key}_{e}"]) / np.sum(R[t]["teacher_0.0"]) for e in EPS] for t in TOPOS])
    ax.plot(x, k.mean(0), ls, color=col, marker=mk, ms=4, lw=1.2, label=lab)
    ax.fill_between(x, k.min(0), k.max(0), color=col, alpha=0.15, lw=0)
ax.set_xlabel("Probability $\\varepsilon$ of a random action per AP and slot (%)")
ax.set_ylabel("Retention $\\kappa$ (%)")
ax.set_xticks(x)
S.grid(ax)
ax.legend(frameon=False, loc="lower left")
fig.tight_layout()
out = Path(sys.argv[1] if len(sys.argv) > 1 else "experiments")
for ext in ("pdf", "png"):
    fig.savefig(out / f"epsilon_random.{ext}", dpi=300)
print("saved", out)
