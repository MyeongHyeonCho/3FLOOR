"""Draw RTX 5090 LIBERO maps and paired results for the complete 12-condition sweep."""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap, to_rgb

HERE = Path(__file__).resolve().parent
for name in (
    "th-cosine-native-results",
    "th-cosine-5090-extension",
    "th-cosine-5090-088-086",
    "",
):
    sys.path.append(str(HERE.parent / name))
import plot_5090 as base
import plot_eight_conditions_5090 as earlier
from plot_extension_5090 import check_profile_sources, join_rows

import coco_style as style

FAMILIES = (
    earlier.OLD,
    earlier.PREVIOUS,
    earlier.NEW,
    ("0.84", "0.82", "0.80", "0.78"),
)
THRESHOLDS = tuple(t for group in FAMILIES for t in group)
CONDITIONS = ("dense", *("th" + t for t in THRESHOLDS))
METHOD = {
    **earlier.METHOD,
    "th0.84": (style.BLUE, "\\\\", "<"),
    "th0.82": (style.GREEN, "++", ">"),
    "th0.80": (style.WHITE, "oo", "X"),
    "th0.78": (style.RED, "\\\\", "p"),
}
NAMES = {
    "01a_extension_maps_084_082": "Th 0.84·0.82의 레이어·단계별 재사용 맵",
    "01b_extension_maps_080_078": "Th 0.80·0.78의 레이어·단계별 재사용 맵",
    "02_branch_reuse": "11개 임계값의 단계별 attention·MLP 재사용률",
    "03_policy_latency": "12개 조건의 정책 호출 P50·P90과 P50 속도비",
    "04_success_and_transitions": "전체 성공률과 dense 대비 짝지은 에피소드의 성공·실패 전환 수",
    "05_success_by_task": "태스크·스위트별 성공 횟수",
    "06_latency_success": "P50 정책 지연시간과 전체 성공률",
}
COLS = (
    "condition",
    "episodes",
    "success",
    "success_pct",
    "median_ms",
    "p90_ms",
    "speedup_vs_dense",
    "timed_calls",
    "gained",
    "lost",
    "reuse_cells",
)


def draw_matrix(ax, codes, palette, xticks, ypositions, ylabels):
    style.axis(ax, grid=None)
    h, w = codes.shape
    cmap = ListedColormap(palette)
    ax.imshow(
        codes,
        cmap=cmap,
        norm=BoundaryNorm(np.arange(len(palette) + 1) - 0.5, len(palette)),
        interpolation="nearest",
        origin="upper",
        aspect="auto",
        rasterized=True,
    )
    ax._coco_categorical_y = True
    ax.set_xticks(range(w), xticks)
    ax.set_yticks(ypositions, ylabels)
    ax.set_xlim(-0.5, w - 0.5)
    ax.set_ylim(h - 0.5, -0.5)
    for edge in np.arange(0.5, w - 1):
        ax.axvline(edge, color=style.BLACK, linewidth=0.35)
    for edge in np.arange(0.5, h - 1):
        ax.axhline(edge, color=style.BLACK, linewidth=0.35)


def check_pixels(fig, panels, colors):
    fig.canvas.draw()
    raw = np.asarray(fig.canvas.buffer_rgba())
    palette = np.rint(255 * np.array([to_rgb(c) for c in colors])).astype("uint8")
    for ax, codes in panels:
        y, x = np.indices(codes.shape)
        # Sample away from both the grid and center-aligned value annotations.
        xy = ax.transData.transform(
            np.column_stack((x.ravel() + 0.38, y.ravel() + 0.33))
        ).astype(int)
        pixels = raw[raw.shape[0] - 1 - xy[:, 1], xy[:, 0], :3]
        base.check(
            np.array_equal(pixels, palette[codes.ravel()]),
            "Matrix colors differ from input values",
        )


def branch_figure(maps):
    colors = (style.WHITE, style.YELLOW, style.GREEN, style.BLUE, style.BLACK)
    fig, axes = style.layout(2, left=0.06, right=0.98, gap=0.06, bottom=0.25, top=0.78)
    n = next(iter(maps.values())).shape[0]
    panels = []
    for b, (ax, label) in enumerate(zip(axes, ("Attention", "MLP"), strict=True)):
        rates = np.stack([100 * m[:, :, b].mean(axis=1) for m in maps.values()], axis=1)
        rates = np.vstack((rates, rates.mean(axis=0)))
        codes = np.select(
            (rates == 0, rates < 50, rates < 80, rates < 100), (0, 1, 2, 3), default=4
        )
        pos = [*range(0, n, 2 if n > 5 else 1), n]
        draw_matrix(
            ax,
            codes,
            colors,
            list(maps),
            pos,
            ["All" if k == n else str(k) for k in pos],
        )
        base.panel(ax, chr(97 + b), label)
        panels.append((ax, codes))
    axes[0].set_ylabel("Denoising step")
    style.legend(
        fig,
        axes,
        list(
            zip(
                ("0%", ">0 to <50%", "50 to <80%", "80 to <100%", "100%"),
                colors,
                strict=True,
            )
        ),
    )
    check_pixels(fig, panels, colors)
    return fig


def task_figure(tasks):
    """Print exact paired counts; the cell color denotes direction vs. dense."""
    spatial = "libero_spatial"
    long = "libero_10"
    groups = [
        [(spatial, t, str(t)) for t in range(5)],
        [(spatial, t, str(t)) for t in range(5, 10)],
        [(long, t, str(t)) for t in (0, 8, 9)]
        + [(spatial, None, "Spatial /100"), (long, None, "L10 /30")],
    ]
    titles = (
        "Spatial tasks 0–4 (n = 10)",
        "Spatial tasks 5–9 (n = 10)",
        "LIBERO-10 tasks (n = 10) and suite totals",
    )
    fig, axes = style.layout(
        3, left=0.051, right=0.985, gap=0.079, bottom=0.26, top=0.78
    )
    colors = (style.WHITE, style.YELLOW, style.GREEN)
    panels = []
    for i, (ax, items) in enumerate(zip(axes, groups, strict=True)):
        rows = []
        for suite, t, _ in items:
            members = base.SUITE_TASKS[suite] if t is None else (t,)
            rows.append(
                [sum(tasks[c, suite, j][0] for j in members) for c in CONDITIONS]
            )
        values = np.asarray(rows)
        diff = values - values[:, :1]
        codes = np.where(diff > 0, 2, np.where(diff < 0, 1, 0))
        draw_matrix(
            ax,
            codes,
            colors,
            ["Dense", *(v[1:] for v in THRESHOLDS)],
            range(len(items)),
            [label for _, _, label in items],
        )
        for (r, c), count in np.ndenumerate(values):
            ax.text(c, r, str(count), ha="center", va="center", clip_on=True)
        panels.append((ax, codes))
        base.panel(ax, chr(97 + i), titles[i])
    axes[0].set_ylabel("Task ID")
    style.legend(
        fig,
        axes,
        [
            ("Equal successes", style.WHITE),
            ("Fewer than dense", style.YELLOW),
            ("More than dense", style.GREEN),
        ],
    )
    check_pixels(fig, panels, colors)
    return fig


def tradeoff(summary):
    fig, (ax,) = style.layout(
        left=0.079, right=0.977, bottom=0.27, top=0.78, double=True
    )
    style.axis(ax, grid="both")
    ax.tick_params(axis="x", pad=12)
    xs = np.array([float(r["median_ms"]) for r in summary])
    ys = np.array([float(r["success_pct"]) for r in summary])
    legend = []
    for mode, x, y in zip(CONDITIONS, xs, ys, strict=True):
        color, _, mark = METHOD[mode]
        ax.plot(
            x,
            y,
            linestyle="none",
            marker=mark,
            markersize=10,
            markerfacecolor=color,
            markeredgecolor=style.BLACK,
        )
        legend.append(
            ("Dense" if mode == "dense" else base.display(mode), color, None, mark)
        )
    margin = max(np.ptp(xs) * 0.09, 0.5)
    style.ticks(
        ax, style.nice_ticks(max(0, xs.min() - margin), xs.max() + margin), which="x"
    )
    style.ticks(
        ax, style.nice_ticks(max(0, ys.min() - 0.75), min(100, ys.max() + 0.75))
    )
    ax.set_xlabel("P50 end-to-end policy latency (ms)")
    ax.set_ylabel("Success rate (%)")
    style.legend(fig, (ax,), legend)
    return fig


def overview(sweeps):
    fig, axes = style.layout(3, left=0.06, right=0.984, gap=0.07, bottom=0.25, top=0.79)
    for i, (key, ylabel, title) in enumerate(
        (
            ("success_pct", "Success rate (%)", "Closed-loop success"),
            ("median_ms", "P50 latency (ms)", "Median policy latency"),
            ("p90_ms", "P90 latency (ms)", "Tail policy latency"),
        )
    ):
        ax = axes[i]
        style.axis(ax)
        vals = [[float(r[key]) for r in v] for v in sweeps.values()]
        base.bars(ax, range(len(CONDITIONS)), vals, (style.BLACK, style.RED))
        base.categories(ax, ["Dense", *(v[1:] for v in THRESHOLDS)])
        if key == "success_pct":
            style.ticks(ax, base.FULL_RATE)
        else:
            base.positive_ticks(ax, max(map(max, vals)))
        ax.set_ylabel(ylabel)
        base.panel(ax, chr(97 + i), title)
    style.legend(
        fig,
        axes,
        [
            (base.PAIRS[k][0], c)
            for k, c in zip(sweeps, (style.BLACK, style.RED), strict=True)
        ],
    )
    return fig


def write_csv(path, fields, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def guide(out, states, complete):
    lines = [
        "# RTX 5090 · LIBERO 코사인 임계값 12개 조건 비교",
        "",
        "Dense와 Th 0.98부터 0.78까지 0.02 간격의 11개 재사용 조건을 비교한다. 0.84, 0.82, 0.80, 0.78의 고정 맵은 앞선 조건과 동일한 프로파일 26개 에피소드와 호출별 코사인의 에피소드 가중 P10을 사용한다.",
        "",
        "각 모델·조건의 폐루프 성공률은 13개 태스크에서 초기 상태 10개씩 평가한 130회가 기준이다. 지연시간은 시뮬레이터를 제외한 전체 정책 호출 시간이다. GPU 독립 실행에서 워밍업 3회 후 각 평가 에피소드의 첫 dense 관측·고정 노이즈로 130회 측정했다. 속도비는 dense P50을 해당 조건 P50으로 나눈 값이다.",
        "",
    ]
    if complete:
        stem = "00_twelve_condition_overview"
        lines.extend(
            [
                f"두 모델의 성공률·P50·P90 비교. [PNG]({stem}.png) · [PDF]({stem}.pdf) · [24개 모델·조건 수치](twelve_condition_results.csv)",
                "",
            ]
        )
    if any(states.values()):
        lines.extend(
            [
                "단계별 재사용률 도표에서 All은 첫 단계를 포함한 전체 평균이다. [분기·단계별 정확한 재사용 수와 비율](branch_reuse_by_step.csv)",
                "",
            ]
        )
    for pair, (model, steps, _) in base.PAIRS.items():
        lines.extend([f"## {model} · {steps}단계", ""])
        count = states.get(pair, 0)
        for stem, label in list(NAMES.items())[:count]:
            lines.append(
                f"- {label}. [PNG]({pair}/{stem}.png) · [PDF]({pair}/{stem}.pdf)"
            )
        if count < len(NAMES):
            lines.extend(
                [
                    "",
                    "폐루프 평가와 독립 지연시간 집계를 기다리고 있다."
                    if count
                    else "재사용 맵을 집계하는 중이다.",
                ]
            )
        lines.append("")
    if any(states.values()):
        lines.extend(
            [
                "태스크 그림의 셀 숫자는 성공 횟수다. 각 태스크의 분모는 10이며 Spatial 전체는 100, LIBERO-10 세 태스크 전체는 30이다. 같은 행에서 dense 대비 성공 수의 방향을 색으로 표시했다. [렌더링·범례 검증](coco-validation.json)",
                "",
            ]
        )
    (out / "README.md").write_text("\n".join(lines))


def render(roots, out, require_complete=False):
    paths = [Path(p).resolve() for p in roots]
    out = Path(out).resolve()
    if any(out == p or p in out.parents for p in paths[:-1]):
        raise ValueError("Choose a separate destination for the new release")
    out.mkdir(parents=True, exist_ok=True)
    plans = [base.read_json(p / "plan.json") for p in paths]
    style.RECORDS.clear()
    states = {}
    sweeps = {}
    coverage = []
    for pair in base.PAIRS:
        p = plans[0][pair]
        expected = {j["id"] for j in p["profile"]}
        stages = []
        for root, conf, ts in zip(paths, plans, FAMILIES, strict=True):
            cfg = conf[pair]
            if tuple(cfg["thresholds"]) != ts or any(
                cfg[k] != p[k] for k in ("profile", "eval")
            ):
                raise ValueError(
                    f"Changed profile/evaluation manifest or threshold set at {root}/{pair}"
                )
            stages.append(base.maps_for(pair, root / pair, ts, expected))
        states[pair] = 0
        if any(m is None for m in stages[:-1]):
            raise ValueError(f"Missing earlier release maps for {pair}")
        if stages[-1] is None:
            continue
        for root, m in zip(paths[1:], stages[1:], strict=True):
            check_profile_sources(paths[0], root, p, pair, m)
        maps = {t: m for group in stages for t, m in group.items()}
        prefix = out / pair
        for stem, subset in zip(
            list(NAMES)[:2], (FAMILIES[-1][:2], FAMILIES[-1][2:]), strict=True
        ):
            style.save(base.map_figure({t: maps[t] for t in subset}), prefix / stem)
        style.save(branch_figure(maps), prefix / "02_branch_reuse")
        states[pair] = 3
        for t, data in maps.items():
            steps, layers, _ = data.shape
            for i, branch in enumerate(("attn", "mlp")):
                totals = data[:, :, i].sum(axis=1)
                for step, value, n in [
                    *((k, int(c), layers) for k, c in enumerate(totals)),
                    ("All", int(totals.sum()), steps * layers),
                ]:
                    coverage.append(
                        {
                            "pair": pair,
                            "threshold": t,
                            "branch": branch,
                            "step": step,
                            "reused_cells": value,
                            "total_cells": n,
                            "reuse_pct": 100 * value / n,
                        }
                    )
        last = earlier.extension_summary(paths[0], paths[-1], pair, p, stages[-1])
        if last is None:
            continue
        merged = base.checked_summary(paths[0] / pair, p, stages[0])
        if merged is None:
            raise ValueError(f"Missing verified dense/initial results for {pair}")
        for root, m in zip(paths[1:-1], stages[1:-1], strict=True):
            prior = earlier.extension_summary(paths[0], root, pair, p, m)
            if prior is None:
                raise ValueError(f"Missing predecessor results {root}/{pair}")
            merged = join_rows(merged, prior)
        rows, tasks = join_rows(merged, last)
        if [r["condition"] for r in rows] != list(CONDITIONS):
            raise ValueError(f"Expected 12 ordered conditions for {pair}")
        for stem, fig in (
            ("03_policy_latency", base.latency_figure(rows)),
            ("04_success_and_transitions", base.success_figure(rows)),
            ("05_success_by_task", task_figure(tasks)),
            ("06_latency_success", tradeoff(rows)),
        ):
            style.save(fig, prefix / stem)
        states[pair] = len(NAMES)
        sweeps[pair] = rows
    if coverage:
        write_csv(out / "branch_reuse_by_step.csv", coverage[0].keys(), coverage)
    complete = len(sweeps) == len(base.PAIRS)
    if complete:
        style.save(overview(sweeps), out / "00_twelve_condition_overview")
        write_csv(
            out / "twelve_condition_results.csv",
            ["pair", *COLS],
            (
                {"pair": k, **{c: r[c] for c in COLS}}
                for k, rows in sweeps.items()
                for r in rows
            ),
        )
    if style.RECORDS:
        style.write_report(out / "coco-validation.json")
    guide(out, states, complete)
    print(json.dumps(states))
    if require_complete and not complete:
        raise SystemExit("Missing complete paired rollouts or isolated timings")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "prior-092-090", "prior-088-086", "results", "out"):
        ap.add_argument("--" + name, type=Path, required=True)
    ap.add_argument("--require-complete", action="store_true")
    a = ap.parse_args()
    render(
        (a.baseline, a.prior_092_090, a.prior_088_086, a.results),
        a.out,
        a.require_complete,
    )
