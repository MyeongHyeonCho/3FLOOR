"""Publish the 5090 extension maps and the six-condition LIBERO comparison."""

import argparse
import csv
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

# The original validated plotter and renderer also ship in the reproduction tree.
HERE = Path(__file__).resolve().parent
sys.path.extend((str(HERE.parent / "th-cosine-native-results"), str(HERE.parent)))
import plot_5090 as base

import coco_style as style

OLD = ("0.98", "0.96", "0.94")
NEW = ("0.92", "0.90")
CONDITIONS = ("dense", *("th" + t for t in (*OLD, *NEW)))
# A sixth method uses a hatched, unfilled bar and an open hexagon. Thus only
# the five CoCo series colors are used, and the sixth series remains distinct.
METHOD = {
    "dense": (style.BLACK, None, "s"),
    "th0.98": (style.RED, None, "o"),
    "th0.96": (style.YELLOW, None, "D"),
    "th0.94": (style.GREEN, None, "^"),
    "th0.92": (style.BLUE, None, "v"),
    "th0.90": (style.WHITE, "///", "h"),
}
NAMES = {
    "01_extension_maps": "새 두 임계값의 레이어·단계·분기 재사용 결정",
    "02_branch_reuse": "다섯 임계값의 단계별 attention·MLP 재사용률",
    "03_policy_latency": "여섯 조건의 정책 호출 P50·P90과 P50 속도비",
    "04_success_and_transitions": "전체 성공률과 dense 대비 짝지은 에피소드의 성공·실패 전환 수",
    "05_success_by_task": "태스크와 LIBERO 스위트별 성공률",
    "06_latency_success": "P50 정책 지연시간과 전체 성공률",
}


def plot_groups(ax, group_count, series):
    width = 0.74 / len(series)
    for i, (mode, values) in enumerate(series.items()):
        color, hatch, _ = METHOD[mode]
        x = np.arange(group_count) + (i - (len(series) - 1) / 2) * width
        ax.bar(
            x,
            values,
            width,
            color=color,
            edgecolor=style.BLACK,
            hatch=hatch,
            linewidth=0.40,
            zorder=3,
        )


def legend_modes(fig, axes, modes, *, marker=False):
    items = []
    for mode in modes:
        color, hatch, shape = METHOD[mode]
        label = "Dense" if mode == "dense" else "Th " + base.display(mode)
        items.append((label, color, hatch, shape if marker else None))
    style.legend(fig, axes, items)


def branch_figure(maps):
    fig, axes = style.layout(2, left=0.06, right=0.98, gap=0.06, bottom=0.25, top=0.79)
    steps = next(iter(maps.values())).shape[0]
    for b, (ax, name) in enumerate(zip(axes, ("Attention", "MLP"), strict=True)):
        style.axis(ax)
        series = {}
        for t, m in maps.items():
            values = 100 * m[:, :, b].mean(axis=1)
            series["th" + t] = [*values, values.mean()]
        plot_groups(ax, steps + 1, series)
        base.categories(ax, [str(k) for k in range(steps)] + ["All"])
        style.ticks(ax, base.FULL_RATE)
        base.panel(ax, chr(97 + b), name)
    axes[0].set_ylabel("Reused branch cells (%)")
    legend_modes(fig, axes, series)
    return fig


def tasks_figure(tasks):
    fig, axes = style.layout(2, left=0.065, right=0.98, gap=0.06, bottom=0.25, top=0.79)
    for i, (suite, suite_name) in enumerate(base.SUITES.items()):
        ids = base.SUITE_TASKS[suite]
        group = {}
        for mode in CONDITIONS:
            counts = [tasks[mode, suite, t] for t in ids]
            wins, total = map(sum, zip(*counts, strict=True))
            group[mode] = [*(100 * w / n for w, n in counts), 100 * wins / total]
        ax = axes[i]
        style.axis(ax)
        plot_groups(ax, len(ids) + 1, group)
        base.categories(ax, [str(t) for t in ids] + ["All"])
        style.ticks(ax, base.FULL_RATE)
        base.panel(ax, chr(97 + i), suite_name)
    axes[0].set_ylabel("Task success rate (%)")
    legend_modes(fig, axes, CONDITIONS)
    return fig


def tradeoff_figure(summary):
    # Two-column width keeps all six labels and glyphs on one legend row.
    fig, (ax,) = style.layout(
        1, left=0.078, right=0.977, bottom=0.265, top=0.79, double=True
    )
    style.axis(ax, grid="both")
    ax.tick_params(axis="x", pad=12)
    x = np.array([float(r["median_ms"]) for r in summary])
    y = np.array([float(r["success_pct"]) for r in summary])
    for mode, v, w in zip(CONDITIONS, x, y, strict=True):
        color, _, mark = METHOD[mode]
        ax.plot(
            v,
            w,
            marker=mark,
            markerfacecolor=color,
            markeredgecolor=style.BLACK,
            linestyle="none",
            markersize=10,
        )
    margin = max(float(np.ptp(x)) * 0.09, 0.5)
    style.ticks(
        ax, style.nice_ticks(max(0, x.min() - margin), x.max() + margin), which="x"
    )
    style.ticks(ax, style.nice_ticks(max(0, y.min() - 0.75), min(100, y.max() + 0.75)))
    ax.set_xlabel("P50 end-to-end policy latency (ms)")
    ax.set_ylabel("Success rate (%)")
    legend_modes(fig, (ax,), CONDITIONS, marker=True)
    return fig


def overview(sweeps):
    fig, axes = style.layout(
        3, left=0.062, right=0.985, gap=0.072, bottom=0.25, top=0.79
    )
    modes = [base.display(m) for m in CONDITIONS]
    specs = (
        ("success_pct", "Success rate (%)", "Closed-loop success"),
        ("median_ms", "P50 latency (ms)", "Median latency"),
        ("p90_ms", "P90 latency (ms)", "Tail latency"),
    )
    for i, (key, ylabel, name) in enumerate(specs):
        ax = axes[i]
        style.axis(ax)
        series = [[float(r[key]) for r in value] for value in sweeps.values()]
        base.bars(ax, range(len(modes)), series, (style.BLACK, style.RED))
        base.categories(ax, modes)
        if key == "success_pct":
            style.ticks(ax, base.FULL_RATE)
        else:
            base.positive_ticks(ax, max(map(max, series)))
        ax.set_ylabel(ylabel)
        base.panel(ax, chr(97 + i), name)
    style.legend(
        fig,
        axes,
        [
            (base.PAIRS[k][0], c)
            for k, c in zip(sweeps, (style.BLACK, style.RED), strict=True)
        ],
    )
    return fig


def check_profile_sources(old, new, old_plan, pair, new_maps):
    expected = {job["id"] for job in old_plan["profile"]}
    prior = json.loads((old / pair / "maps/th0.98.json").read_text())[
        "profile_episodes"
    ]

    def source(rows):
        return {r["episode"]: (r["calls"], r["csv_sha256"]) for r in rows}

    old_source = source(prior)
    if set(old_source) != expected:
        raise ValueError(f"Original profile IDs differ from the plan for {pair}")
    for t in new_maps:
        seen = json.loads((new / pair / "maps" / f"th{t}.json").read_text())[
            "profile_episodes"
        ]
        if source(seen) != old_source:
            raise ValueError(
                f"New map {pair} th{t} used different profile observations"
            )


def extension_summary(old, new, pair, old_plan, ext_maps):
    work = new / pair
    if not all((work / name).is_file() for name in ("summary.csv", "by_task.csv")):
        return None
    extend = dict(old_plan, thresholds=list(NEW))
    latency = {
        mode: work / "latency" / (mode + ".json")
        for mode in ("dense", "th0.92", "th0.90")
    }
    original_dense = old / pair / "latency/dense.json"
    if not latency["dense"].exists():
        # Additive releases may carry only the new timing JSONs.
        latency["dense"] = original_dense
    if not all(path.is_file() for path in latency.values()):
        return None
    dense = json.loads(original_dense.read_text())
    for mode, path in latency.items():
        rec = json.loads(path.read_text())
        for field in (
            "gpu_uuid",
            "hostname",
            "input_manifest_sha256",
            "torch_version",
            "cuda_version",
            "steps",
            "n",
        ):
            if rec[field] != dense[field]:
                raise ValueError(
                    f"Unmatched original and extension timing {field} for {pair}/{mode}"
                )
    # Use the original independent validator even for an additive release where
    # the dense reference file lives only in the predecessor's directory.
    if latency["dense"].parent.parent == work:
        return base.checked_summary(work, extend, ext_maps)
    with TemporaryDirectory(prefix="threshold-figure-inputs-") as tmp:
        view = Path(tmp) / pair
        (view / "latency").mkdir(parents=True)
        for name in ("summary.csv", "by_task.csv"):
            (view / name).symlink_to(work / name)
        for mode, path in latency.items():
            (view / "latency" / (mode + ".json")).symlink_to(path)
        return base.checked_summary(view, extend, ext_maps)


def join_rows(previous, next_):
    old_rows, old_tasks = previous
    ext_rows, ext_tasks = next_
    baseline, ext_dense = old_rows[0], ext_rows[0]
    for key in (
        "success",
        "episodes",
        "gained",
        "lost",
        "median_ms",
        "p90_ms",
        "timed_calls",
    ):
        if not np.isclose(float(baseline[key]), float(ext_dense[key])):
            raise ValueError(f"Original and extension dense references differ in {key}")
    for key, counts in ext_tasks.items():
        if key[0] == "dense" and old_tasks[key] != counts:
            raise ValueError(
                f"Original and extension dense task counts differ in {key}"
            )
    return old_rows + ext_rows[1:], old_tasks | ext_tasks


def guide(out, states, have_overview):
    lines = [
        "# RTX 5090 · LIBERO 코사인 임계값 확장",
        "",
        "Dense와 코사인 임계값 0.98, 0.96, 0.94, 0.92, 0.90을 비교한다. 0.92와 0.90은 원래 26개 프로파일 에피소드의 동일한 호출과 에피소드 가중 P10을 사용해 새로 구성한 고정 맵이다.",
        "",
        "조건마다 같은 13개 태스크에서 초기 상태 10개씩 총 130회를 평가한다. 성공·실패 전환은 dense와 동일한 태스크·초기 상태에서 짝지어 집계했다. GPU 지연시간은 독립 실행에서 각 에피소드의 첫 dense 관측을 한 번씩 재생하고, 세 번의 워밍업을 제외한 정책 호출 130개의 P50과 P90을 계산했다. 속도비는 dense P50을 해당 조건 P50으로 나눈 값이다.",
        "",
    ]
    if have_overview:
        stem = "00_six_condition_overview"
        lines.extend(
            [
                f"두 모델의 성공률·P50·P90 비교. [PNG]({stem}.png) · [PDF]({stem}.pdf) · [전체 수치 CSV](six_condition_results.csv)",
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
            lines.append("")
            lines.append(
                "재사용 맵을 집계하는 중이다."
                if count == 0
                else "폐루프 평가와 독립 지연시간 집계를 기다리고 있다."
            )
        lines.append("")
    if any(states.values()):
        lines.extend(
            [
                "분기 재사용률의 All은 항상 계산하는 첫 단계를 포함한다. 태스크별 성공률의 All은 해당 스위트 전체를 뜻한다. 흰 빗금 막대와 속이 빈 육각형은 임계값 0.90이다. [CoCo v1.6 검증 기록](coco-validation.json)",
                "",
            ]
        )
    (out / "README.md").write_text("\n".join(lines))


def write_csv(out, sweeps):
    cols = (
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
    with (out / "six_condition_results.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, ["pair", *cols])
        writer.writeheader()
        for pair, rows in sweeps.items():
            writer.writerows({"pair": pair, **{k: r[k] for k in cols}} for r in rows)


def render(old, new, out, require_complete=False):
    old, new, out = (Path(p).resolve() for p in (old, new, out))
    if out == old or old in out.parents:
        raise ValueError("Set --out to a separate extension/staging directory")
    out.mkdir(parents=True, exist_ok=True)
    configs = base.read_json(old / "plan.json")
    new_configs = (
        base.read_json(new / "plan.json") if (new / "plan.json").is_file() else None
    )
    style.RECORDS.clear()
    states, sweeps = {}, {}
    for pair in base.PAIRS:
        p = configs[pair]
        if new_configs:
            new_p = new_configs[pair]
            if any(new_p[field] != p[field] for field in ("profile", "eval")):
                raise ValueError(
                    f"Original and extension episode manifests differ for {pair}"
                )
        expected = {j["id"] for j in p["profile"]}
        old_maps = base.maps_for(pair, old / pair, OLD, expected)
        if old_maps is None:
            raise ValueError(f"Missing original maps for {pair}")
        next_maps = base.maps_for(pair, new / pair, NEW, expected)
        states[pair] = 0
        if next_maps is None:
            continue
        check_profile_sources(old, new, p, pair, next_maps)
        prefix = out / pair
        style.save(base.map_figure(next_maps), prefix / "01_extension_maps")
        style.save(branch_figure(old_maps | next_maps), prefix / "02_branch_reuse")
        states[pair] = 2
        extension = extension_summary(old, new, pair, p, next_maps)
        if extension is None:
            continue
        previous = base.checked_summary(old / pair, p, old_maps)
        if previous is None:
            raise ValueError(f"Missing original verified summary for {pair}")
        merged, tasks = join_rows(previous, extension)
        if [r["condition"] for r in merged] != list(CONDITIONS):
            raise ValueError(f"Expected six conditions for {pair}")
        sweeps[pair] = merged
        for stem, fig in (
            ("03_policy_latency", base.latency_figure(merged)),
            ("04_success_and_transitions", base.success_figure(merged)),
            ("05_success_by_task", tasks_figure(tasks)),
            ("06_latency_success", tradeoff_figure(merged)),
        ):
            style.save(fig, prefix / stem)
        states[pair] = 6
    complete = len(sweeps) == len(base.PAIRS)
    if complete:
        style.save(overview(sweeps), out / "00_six_condition_overview")
        write_csv(out, sweeps)
    if style.RECORDS:
        style.write_report(out / "coco-validation.json")
    guide(out, states, complete)
    print(json.dumps(states))
    if require_complete and not complete:
        raise SystemExit(
            "Both closed-loop and isolated timing reports must be complete"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--baseline",
        required=True,
        type=Path,
        help="Original dense, 0.98, 0.96 and 0.94 run directory",
    )
    parser.add_argument(
        "--results", required=True, type=Path, help="New 0.92 and 0.90 run directory"
    )
    parser.add_argument(
        "--out", required=True, type=Path, help="Separate gallery destination"
    )
    parser.add_argument("--require-complete", action="store_true")
    args = parser.parse_args()
    render(args.baseline, args.results, args.out, args.require_complete)
