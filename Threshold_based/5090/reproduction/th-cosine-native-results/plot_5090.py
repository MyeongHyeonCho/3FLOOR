"""Render the native cosine-threshold experiments from completed RTX 5090 results."""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap, to_rgb

# The shared style lives one level above the experiment, or beside this script
# when the run artifacts and plotting sources are copied to another machine.
sys.path.append(str(Path(__file__).resolve().parent.parent))
import coco_style as style

PAIRS = {
    "pi-libero": ("π0.5", 10, 18),
    "gr00t-libero": ("GR00T N1.6", 4, 32),
}
SUITES = {"libero_spatial": "LIBERO-Spatial", "libero_10": "LIBERO-10 subset"}
SUITE_TASKS = {"libero_spatial": tuple(range(10)), "libero_10": (0, 8, 9)}
BRANCHES = ("attn", "mlp")
FULL_RATE = [0, 25, 50, 75, 100]
THRESHOLDS = ["0.98", "0.96", "0.94"]
METHOD_COLORS = [style.BLACK, style.RED, style.YELLOW, style.GREEN]
METHOD_MARKS = ["s", "o", "D", "^"]


def read_json(path):
    return json.loads(path.read_text())


def read_csv(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def check(ok, message):
    if not ok:
        raise ValueError(message)


def maps_for(pair, work, thresholds, expected_profile):
    _, steps, layers = PAIRS[pair]
    maps = {}
    paths = [work / "maps" / f"th{t}.json" for t in thresholds]
    if not all(p.is_file() for p in paths):
        return None
    for t, path in zip(thresholds, paths):
        m = read_json(path)
        check(
            (m["pair"], str(m["threshold"]), m["steps"], m["layers"])
            == (pair, t, steps, layers),
            f"Map identity differs at {path}",
        )
        profile = [r["episode"] for r in m["profile_episodes"]]
        check(
            len(profile) == len(expected_profile) and set(profile) == expected_profile,
            f"Profile episode manifest differs at {path}",
        )
        check(
            all(int(r["calls"]) > 0 for r in m["profile_episodes"]),
            f"Empty profile at {path}",
        )
        data = np.full((steps, layers, 2), -1, dtype=np.int8)
        for c in m["cells"]:
            k, layer, branch = c["step"], c["layer"], c["branch"]
            check(
                0 <= k < steps
                and 0 <= layer < layers
                and branch in BRANCHES
                and type(c["reuse"]) is bool,
                f"Invalid cell in {path}",
            )
            b = BRANCHES.index(branch)
            check(data[k, layer, b] == -1, f"Duplicate cell in {path}")
            data[k, layer, b] = int(c["reuse"])
        check(
            data.min() == 0 and not data[0].any(),
            f"Missing cell or step 0 reuse in {path}",
        )
        selected = {(int(k), int(l), BRANCHES[b]) for k, l, b in np.argwhere(data)}
        check(
            set(map(tuple, m["plan"])) == selected and len(m["plan"]) == len(selected),
            f"Cell decisions and map plan disagree in {path}",
        )
        maps[t] = data
    return maps


def checked_summary(work, config, maps):
    if not all((work / f).is_file() for f in ("summary.csv", "by_task.csv")):
        return None
    conditions = ["dense", *("th" + t for t in config["thresholds"])]
    timing_paths = {mode: work / "latency" / f"{mode}.json" for mode in conditions}
    if not all(path.is_file() for path in timing_paths.values()):
        return None
    expected_ids = {job["id"] for job in config["eval"]}
    timing_manifest = None
    planned_tasks = {(j["suite"], j["task"]) for j in config["eval"]}
    expected_keys = {(c, s, t) for c in conditions for s, t in planned_tasks}
    task_data = {}
    for r in read_csv(work / "by_task.csv"):
        key = r["condition"], r["suite"], int(r["task"])
        check(
            key in expected_keys and key not in task_data,
            f"Unexpected or duplicate task {key}",
        )
        wins, n = int(r["success"]), int(r["episodes"])
        check(
            n == 10 and int(r["timed_calls"]) == 10 and 0 <= wins <= n,
            f"Invalid task counts {key}",
        )
        task_data[key] = (wins, n)
    check(task_data.keys() == expected_keys, f"Incomplete task rows in {work}")
    summary = read_csv(work / "summary.csv")
    check(
        [r["condition"] for r in summary] == conditions,
        f"Condition order or coverage differs in {work}",
    )
    for row in summary:
        mode = row["condition"]
        n, wins = int(row["episodes"]), int(row["success"])
        check(
            n == len(config["eval"])
            and n == 130
            and wins == sum(w for (c, _, _), (w, _) in task_data.items() if c == mode),
            f"Success counts differ across summary and task report: {mode}",
        )
        check(
            np.isclose(float(row["success_pct"]), 100 * wins / n),
            f"Incorrect success rate {mode}",
        )
        cells = 0 if mode == "dense" else int(maps[mode.removeprefix("th")].sum())
        check(
            cells == int(row["reuse_cells"]),
            f"Summary does not match fitted map {mode}",
        )
        gained, lost = int(row["gained"]), int(row["lost"])
        base_wins = int(summary[0]["success"])
        check(
            0 <= gained <= n - base_wins
            and 0 <= lost <= base_wins
            and wins - base_wins == gained - lost,
            f"Invalid paired changes {mode}",
        )
        timing = read_json(timing_paths[mode])
        if timing_manifest is None:
            timing_manifest = timing["input_manifest_sha256"]
        check(
            timing["pair"] == work.name
            and timing["condition"] == mode
            and timing["batch_size"] == 1
            and timing["warmups"] == 3
            and timing["n"] == n
            and timing["gpu"] == row["gpu"]
            and timing["input_manifest_sha256"] == timing_manifest,
            f"Unmatched isolated timing run: {work.name}/{mode}",
        )
        samples = timing["samples"]
        check(
            len(samples) == n
            and {sample["episode_id"] for sample in samples} == expected_ids,
            f"Unmatched isolated observations: {work.name}/{mode}",
        )
        times = np.array([sample["policy_ms"] for sample in samples], dtype=float)
        p50, p90 = float(row["median_ms"]), float(row["p90_ms"])
        check(
            np.all(np.isfinite(times))
            and np.all(times > 0)
            and np.allclose(np.percentile(times, [50, 90]), (p50, p90)),
            f"Reported percentiles differ from isolated samples: {work.name}/{mode}",
        )
        check(
            0 < p50 <= p90 < float("inf")
            and int(row["timed_calls"]) == n
            and np.isclose(
                float(row["speedup_vs_dense"]), float(summary[0]["median_ms"]) / p50
            ),
            f"Invalid latency metrics {mode}",
        )
        check("RTX 5090" in row["gpu"], f"Unexpected GPU in {work}: {row['gpu']}")
    return summary, task_data


def display(mode):
    return "Dense" if mode == "dense" else mode.removeprefix("th")


def method_labels(modes):
    return [
        ("Dense" if m == "dense" else f"Th {display(m)}", col, None, marker)
        for m, col, marker in zip(modes, METHOD_COLORS, METHOD_MARKS)
    ]


def bars(ax, xs, series, colors):
    band = 0.74 / len(series)
    for i, (values, color) in enumerate(zip(series, colors)):
        pos = np.asarray(xs) + (i - (len(series) - 1) / 2) * band
        ax.bar(
            pos,
            values,
            width=band,
            color=color,
            edgecolor=style.BLACK,
            linewidth=0.40,
            zorder=3,
        )


def categories(ax, cats):
    ax.set_xticks(range(len(cats)), cats)
    ax.set_xlim(-0.55, len(cats) - 0.45)


def positive_ticks(ax, maximum, *, integer=False):
    maximum = max(maximum, 3 if integer else 0.1)
    style.ticks(ax, style.nice_ticks(0, maximum * 1.02, zero=True, integer=integer))


def panel(ax, letter, name):
    style.caption(ax, f"({letter}) {name}")


def latency_figure(summary):
    fig, (left, right) = style.layout(
        2, left=0.06, right=0.977, gap=0.08, bottom=0.25, top=0.79
    )
    modes = [r["condition"] for r in summary]
    for ax in (left, right):
        style.axis(ax)
        categories(ax, list(map(display, modes)))
    med = [float(r["median_ms"]) for r in summary]
    tail = [float(r["p90_ms"]) for r in summary]
    bars(left, range(len(modes)), [med, tail], [style.BLACK, style.RED])
    left.set_ylabel("Policy latency (ms)")
    positive_ticks(left, max(tail))
    speed = [float(r["speedup_vs_dense"]) for r in summary]
    bars(right, range(len(modes)), [speed], [style.BLACK])
    style.reference(right, 1)
    right.set_ylabel("P50 speedup (×)")
    positive_ticks(right, max(speed))
    panel(left, "a", "End-to-end policy call")
    panel(right, "b", "Speedup relative to dense")
    style.legend(fig, (left,), [("P50", style.BLACK), ("P90", style.RED)])
    return fig


def success_figure(summary):
    fig, (left, right) = style.layout(
        2, left=0.06, right=0.977, gap=0.08, bottom=0.25, top=0.79
    )
    modes = [r["condition"] for r in summary]
    for ax in (left, right):
        style.axis(ax)
        categories(ax, list(map(display, modes)))
    bars(
        left,
        range(len(modes)),
        [[float(r["success_pct"]) for r in summary]],
        [style.BLACK],
    )
    style.ticks(left, FULL_RATE)
    left.set_ylabel("Success rate (%)")
    panel(left, "a", f"Closed-loop success (n = {summary[0]['episodes']})")
    gain = [int(r["gained"]) for r in summary]
    loss = [int(r["lost"]) for r in summary]
    bars(right, range(len(modes)), [gain, loss], [style.RED, style.YELLOW])
    right.set_ylabel("Paired episodes")
    positive_ticks(right, max(gain + loss), integer=True)
    panel(right, "b", "Changes relative to dense")
    style.legend(
        fig,
        (right,),
        [("Failure → success", style.RED), ("Success → failure", style.YELLOW)],
    )
    return fig


def task_figure(summary, task_data):
    modes = [r["condition"] for r in summary]
    fig, axes = style.layout(2, left=0.065, right=0.98, gap=0.06, bottom=0.25, top=0.79)
    for i, (suite, name) in enumerate(SUITES.items()):
        ax = axes[i]
        style.axis(ax)
        tasks = SUITE_TASKS[suite]
        groups = []
        for mode in modes:
            counts = [task_data[mode, suite, task] for task in tasks]
            rates = [100 * w / n for w, n in counts]
            pooled = 100 * sum(w for w, _ in counts) / sum(n for _, n in counts)
            groups.append(rates + [pooled])
        bars(ax, range(len(tasks) + 1), groups, METHOD_COLORS)
        categories(ax, [str(t) for t in tasks] + ["All"])
        style.ticks(ax, FULL_RATE)
        panel(ax, chr(97 + i), name)
    axes[0].set_ylabel("Task success rate (%)")
    style.legend(fig, axes, [(name, col) for name, col, _, _ in method_labels(modes)])
    return fig


def tradeoff_figure(summary):
    fig, (ax,) = style.layout(left=0.125, right=0.973, bottom=0.265, top=0.79)
    style.axis(ax, grid="both")
    ax.tick_params(axis="x", pad=12)
    x = np.array([float(r["median_ms"]) for r in summary])
    y = np.array([float(r["success_pct"]) for r in summary])
    for v, w, color, marker in zip(x, y, METHOD_COLORS, METHOD_MARKS):
        ax.plot(
            v,
            w,
            marker=marker,
            color=color,
            markeredgecolor=style.BLACK,
            linestyle="none",
            markersize=10,
        )
    margin = max(float(np.ptp(x)) * 0.09, 0.5)
    style.ticks(
        ax, style.nice_ticks(max(0, x.min() - margin), x.max() + margin), which="x"
    )
    ticks = style.nice_ticks(max(0, y.min() - 0.75), min(100, y.max() + 0.75))
    style.ticks(ax, ticks)
    ax.set_xlabel("P50 end-to-end policy latency (ms)")
    ax.set_ylabel("Success rate (%)")
    style.legend(fig, (ax,), method_labels([r["condition"] for r in summary]))
    return fig


def map_figure(maps):
    # Bits 0/1 encode attention/MLP decisions at one layer and step.
    colors = (style.WHITE, style.RED, style.YELLOW, style.BLACK)
    cmap = ListedColormap(colors)
    fig, axes = style.layout(
        len(maps),
        left=0.057,
        right=0.976,
        gap=0.045,
        bottom=0.29,
        top=0.79,
        double=True,
    )
    panels = []
    for i, ((threshold, data), ax) in enumerate(zip(maps.items(), axes)):
        n, layers, _ = data.shape
        state = (data[:, :, 0] + 2 * data[:, :, 1]).T
        style.axis(ax, grid=None)
        ax.imshow(
            state,
            cmap=cmap,
            norm=BoundaryNorm([-0.5, 0.5, 1.5, 2.5, 3.5], 4),
            interpolation="nearest",
            origin="lower",
            aspect="auto",
            rasterized=True,
        )
        ax.set_xticks(np.arange(n))
        # Categorical index ticks denote the centers of actual layer/step bins.
        ax._coco_categorical_y = True
        layer_ticks = sorted({*range(0, layers, 5 if layers < 20 else 10), layers - 1})
        if layers - layer_ticks[-2] <= 3:
            layer_ticks.pop(-2)
        ax.set_yticks(layer_ticks)
        ax.set_xlim(-0.5, n - 0.5)
        ax.set_ylim(-0.5, layers - 0.5)
        for edge in np.arange(0.5, n - 1):
            ax.axvline(edge, color=style.BLACK, linewidth=0.35)
        ax.set_xlabel("Denoising step")
        panel(ax, chr(97 + i), f"Th {threshold}")
        panels.append((ax, state))
    axes[0].set_ylabel("Expert layer")
    style.legend(
        fig,
        axes,
        list(
            zip(
                ("Both computed", "Attention reused", "MLP reused", "Both reused"),
                colors,
            )
        ),
    )
    # Verify each rendered cell center, including orientation and legends' bit order.
    fig.canvas.draw()
    canvas = np.asarray(fig.canvas.buffer_rgba())
    reference = np.rint(255 * np.array([to_rgb(c) for c in colors])).astype("uint8")
    for ax, state in panels:
        yy, xx = np.indices(state.shape)
        pixels = ax.transData.transform(
            np.column_stack((xx.ravel(), yy.ravel()))
        ).astype(int)
        drawn = canvas[canvas.shape[0] - 1 - pixels[:, 1], pixels[:, 0], :3]
        check(
            np.array_equal(drawn, reference[state.ravel()]),
            "Rendered map cell differs from fitted plan",
        )
    return fig


def reuse_figure(maps):
    fig, axes = style.layout(2, left=0.06, right=0.98, gap=0.06, bottom=0.25, top=0.79)
    for b, (ax, branch) in enumerate(zip(axes, ("Attention", "MLP"))):
        style.axis(ax)
        n = next(iter(maps.values())).shape[0]
        rates = []
        for data in maps.values():
            step = 100 * data[:, :, b].mean(axis=1)
            rates.append([*step, 100 * data[:, :, b].mean()])
        bars(ax, range(n + 1), rates, METHOD_COLORS[1:])
        categories(ax, [str(s) for s in range(n)] + ["All"])
        style.ticks(ax, FULL_RATE)
        panel(ax, chr(97 + b), branch)
    axes[0].set_ylabel("Reused branch cells (%)")
    style.legend(fig, axes, [(f"Th {t}", c) for t, c in zip(maps, METHOD_COLORS[1:])])
    return fig


def write_guide(out, report):
    names = {
        "01_threshold_maps": "임계값별 expert 레이어·denoising 단계의 고정 재사용 맵",
        "02_reuse_by_step": "단계별 attention·MLP 재사용 비율",
        "03_policy_latency": "정책 호출 P50·P90과 dense 대비 P50 속도비",
        "04_success_and_transitions": "폐루프 성공률과 동일 에피소드의 성공·실패 전환 수",
        "05_success_by_task": "태스크별 성공률과 스위트 전체 성공률",
        "06_latency_success": "P50 정책 지연시간과 전체 성공률",
    }
    lines = [
        "# RTX 5090 · 코사인 임계값 기준 재사용",
        "",
        (
            "프로파일은 13개 태스크에서 태스크당 초기 상태 2개로 수집했다. 각 고정 맵은 "
            "에피소드 가중 P10과 마지막으로 계산한 단계의 출력을 비교해 만든다. "
            "단계별 재사용 비율은 해당 분기의 재사용 레이어 수를 레이어 수로 나눈 값이다. "
            "재사용 도표의 All은 항상 계산하는 첫 단계를 포함한 전체 단계 평균이다."
        ),
        "",
        (
            "폐루프 평가는 LIBERO-Spatial 10개 태스크와 LIBERO-10의 태스크 0·8·9 각각에서 "
            "동일한 초기 상태 10개를 사용한다. 태스크 도표의 All은 스위트별로 성공한 에피소드 수를 전체 에피소드 수로 나눈 값이다. "
            "지연시간은 다른 GPU 추론을 중지한 상태에서 각 평가 에피소드의 첫 dense 관측을 조건별로 한 번씩 재생해 측정한다. 세 번의 워밍업 후 수집한 130개 동일 관측의 정책 호출로 P50·P90을 계산한다. "
            "속도비는 dense P50을 각 조건 P50으로 나눈 값이다."
        ),
        "",
    ]
    for pair, (model, steps, _) in PAIRS.items():
        lines.extend([f"## {model} · LIBERO · {steps}단계", ""])
        allowed = (
            6
            if report[pair] == "complete"
            else 2
            if report[pair].startswith("fitted")
            else 0
        )
        for number, (stem, label) in enumerate(names.items(), 1):
            if number <= allowed:
                path = f"{pair}/{stem}"
                lines.append(f"- {label}. [PNG]({path}.png) · [PDF]({path}.pdf)")
        if allowed < 6:
            lines.append(
                "폐루프 평가 집계 대기 중." if allowed else "재사용 맵 생성 대기 중."
            )
        lines.append("")
    gap_figure = "07_calibration_cosine_by_step_gap"
    if all((out / f"{gap_figure}.{ext}").is_file() for ext in ("png", "pdf")):
        lines.extend(
            [
                "## 프로파일 코사인 분포",
                "",
                f"두 모델의 denoising 단계 간격별 프로파일 결과. [PNG]({gap_figure}.png) · [PDF]({gap_figure}.pdf)",
                "",
            ]
        )
    lines.extend(
        [
            (
                "CoCo v1.6의 고정 크기 캔버스, 24 pt 글꼴과 300 dpi PNG를 사용했다. "
                "실제 글꼴, 축 경계와 범례 여백은 [검증 기록](coco-validation.json)에 있다."
            ),
            "",
        ]
    )
    (out / "README.md").write_text("\n".join(lines))


def render(results, out, *, require_complete=False):
    config = read_json(results / "plan.json")
    out.mkdir(parents=True, exist_ok=True)
    style.RECORDS.clear()
    report = {}
    for pair in PAIRS:
        p = config[pair]
        check(
            p["thresholds"] == THRESHOLDS
            and len(p["profile"]) == 26
            and len(p["eval"]) == 130,
            f"Unexpected 5090 plan for {pair}",
        )
        prefix = out / pair
        expected_profile = {job["id"] for job in p["profile"]}
        maps = maps_for(pair, results / pair, p["thresholds"], expected_profile)
        if maps is None:
            report[pair] = "awaiting fitted maps"
            continue
        style.save(map_figure(maps), prefix / "01_threshold_maps")
        style.save(reuse_figure(maps), prefix / "02_reuse_by_step")
        validated = checked_summary(results / pair, p, maps)
        if validated is None:
            report[pair] = "fitted maps ready; awaiting closed-loop reports"
            continue
        s, tasks = validated
        for name, fig in (
            ("03_policy_latency", latency_figure(s)),
            ("04_success_and_transitions", success_figure(s)),
            ("05_success_by_task", task_figure(s, tasks)),
            ("06_latency_success", tradeoff_figure(s)),
        ):
            style.save(fig, prefix / name)
        report[pair] = "complete"
    if style.RECORDS:
        style.write_report(out / "coco-validation.json")
        write_guide(out, report)
    print(json.dumps(report, ensure_ascii=False))
    if require_complete and any(status != "complete" for status in report.values()):
        raise SystemExit("One or more 5090 pairs are not yet complete")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results", type=Path, required=True, help="Run root containing plan.json"
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Destination for per-pair PNG/PDF figures",
    )
    parser.add_argument(
        "--require-complete",
        action="store_true",
        help="Fail if either evaluation report is pending",
    )
    a = parser.parse_args()
    render(a.results.resolve(), a.out.resolve(), require_complete=a.require_complete)
