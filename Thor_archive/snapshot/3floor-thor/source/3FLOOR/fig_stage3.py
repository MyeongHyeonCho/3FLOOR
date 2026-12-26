"""Stage-3 figure: closed-loop success rate per config with Wilson 95% CI (CPU only).

Left: all paired episodes (Spatial 100 + libero_10 60). Right: libero_10 task 8 pooled over the stage-3 inits (0-19)
and the replication inits (20-49) where available. Colors: reuse = categorical slot 1 (blue), step reduction = slot 2
(orange), 10-step baseline = neutral gray (reference palette; slots 1-2 are documented as validated all-pairs).
"""

import json
from math import sqrt
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
S3, REP = HERE / "results/stage3", HERE / "results/stage3_rep"
ORDER = ["base10", "S6", "S4", "U_r4", "M_40", "M_60"]
LABEL = {"base10": "10-step (base)", "S6": "S6: 6 steps (40%)", "S4": "S4: 4 steps (60%)",
         "U_r4": "U_r4: uniform reuse (40%)", "M_40": "M_40: sensitivity map (40%)", "M_60": "M_60 = U_r6 (60%)"}
COL = {"base": "#8a8a8a", "S": "#f47230", "R": "#257de0"}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"


def fam(n):
    return "base" if n == "base10" else ("S" if n.startswith("S") else "R")


def load(root, n):
    f = root / n / "episodes.jsonl"
    return [json.loads(l) for l in f.read_text().splitlines() if l.strip()] if f.exists() else []


def wilson(k, n, z=1.96):
    if n == 0:
        return 0, 0, 0
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return p, c - h, c + h


def panel(ax, rows, title):
    names = [n for n in ORDER if n in rows]
    for i, n in enumerate(names):
        k, m = rows[n]
        p, lo, hi = wilson(k, m)
        y = len(names) - 1 - i
        ax.plot([lo * 100, hi * 100], [y, y], color=COL[fam(n)], lw=2, solid_capstyle="round")
        ax.plot(p * 100, y, "o", ms=8, color=COL[fam(n)], mec="white", mew=2, zorder=3)
        ax.text(hi * 100 + 0.8, y, f"{k}/{m}", va="center", ha="left", fontsize=9, color=TEXT2)
    if "base10" in rows:
        k, m = rows["base10"]
        ax.axvline(k / m * 100, color=COL["base"], lw=1, ls=":", zorder=0)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels([LABEL[n] for n in reversed(names)], fontsize=9, color=TEXT)
    ax.set_title(title, fontsize=10, color=TEXT, loc="left")
    ax.set_xlabel("success rate (%), Wilson 95% CI", fontsize=9, color=TEXT2)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=TEXT2, length=0)


def main():
    allr, t8 = {}, {}
    for n in ORDER:
        e = load(S3, n)
        if not e:
            continue
        allr[n] = (sum(r["success"] for r in e), len(e))
        e8 = [r for r in e if r["suite"] == "libero_10" and r["task"] == 8] + [r for r in load(REP, n)]
        t8[n] = (sum(r["success"] for r in e8), len(e8))
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8), gridspec_kw={"width_ratios": [1, 1]})
    panel(axes[0], allr, "All paired episodes\n(Spatial 100 + libero_10 60)")
    nrep = {n: len(load(REP, n)) for n in t8}
    rep = [n for n, v in nrep.items() if v]
    panel(axes[1], t8, "libero_10 task 8, inits 0-19" + (f"\n{', '.join(rep)}: + unseen inits 20-49 (n=50)" if rep else ""))
    axes[0].set_xlim(80, 101)
    axes[1].set_xlim(40, 101)
    handles = [plt.Line2D([], [], marker="o", ls="-", color=COL[f], ms=7, lw=2, label=l)
               for f, l in (("base", "10-step baseline"), ("S", "step reduction"), ("R", "module-output reuse"))]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=9, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("Stage 3: closed-loop success, pi0.5 LIBERO (eager, GPU1, same seed and noise per episode)",
                 fontsize=11, color=TEXT, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))
    out = HERE / "figs/stage3_sr.png"
    fig.savefig(out, dpi=130, facecolor="white")
    print(out, allr, t8)


if __name__ == "__main__":
    main()
