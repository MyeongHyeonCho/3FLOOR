"""Render model–benchmark plots from the completed evaluation records."""
from argparse import ArgumentParser
import json
from collections import Counter
from pathlib import Path
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from matplotlib.patches import Rectangle

from coco_style import BLACK, BLUE, GREEN, RED, WHITE, YELLOW
from coco_style import axis, caption, layout, legend, nice_ticks, reference, save, ticks, write_report
from compare_episodes import pair, records
from plot_action_error import action_error_figure
from plot_mac import mac_savings
from progress import FIG, L, R, ROOT, X

PAIRS = {
    "groot-libero": ("GR00T N1.6 · LIBERO", "groot-n1.6-libero", L, "groot16_libero",
                   ("base10", "M_40", "S6", "U_r4", "M_60", "S4")),
    "groot-kitchen": ("GR00T N1.6 · RoboCasa 24", "groot-n1.6-robocasa24", R, "groot16_robocasa",
                     ("base10", "M_40", "S6", "native4", "N4_native_M_40", "S2")),
    "xiaomi-kitchen": ("Xiaomi-Robotics-1 · RoboCasa 24", "xiaomi-robotics-1-robocasa24", X,
                      "xiaomi_robocasa", ("S10", "M40_N10", "S6", "S5", "M40_N5", "S3")),
}
CHARTS = (
    ("01_e2e_latency", "E2E 추론 지연시간과 기준 대비 배속"),
    ("02_success_rate", "성공률과 동일 초기 상태에서 바뀐 결과"),
    ("03_latency_success_tradeoff", "E2E 지연시간과 성공률의 관계"),
    ("04_task_breakdown", "태스크별 성공 건수와 지연시간 배속"),
    ("05_expert_compute_latency", "예상 expert MAC과 실측 지연시간 절감"),
    ("06_heldout_action_error", "검증 관측에서의 액션 오차"),
)


def episode_task(key):
    return f"{key[0]}:{key[1]}" if len(key) == 3 else key[0]


def timing_key(row):
    return row["task"], row["init"] if "init" in row else row["repeat"]


def summary(samples):
    return dict(median=float(np.median(samples)), p90=float(np.percentile(samples, 90)))


def collect(key, episodes):
    _, _, root, _, modes = PAIRS[key]
    timing = json.loads((root / "results/latency_brief.json").read_text())["conditions"]
    if key == "groot-libero":
        tasks = [f"libero_spatial:{n}" for n in range(10)] + [f"libero_10:{n}" for n in (0, 8, 9)]
    else:
        tasks = list(json.loads((ROOT / "robocasa24.json").read_text())["task_horizons_Xiaomi"])
    base = modes[0]
    mac = mac_savings(key)
    expected_keys = episodes[base].keys()
    expected_samples = {timing_key(row) for row in timing[base]["samples"]}
    stats, per_task = {}, {}
    for mode in modes:
        samples = timing[mode]["samples"]
        if (episodes[mode].keys() != expected_keys or len(expected_keys) != (160 if key == "groot-libero" else 24)
                or {timing_key(row) for row in samples} != expected_samples
                or len(expected_samples) != len(samples)
                or Counter(row["task"] for row in samples) != {task: 2 for task in tasks}
                or any(not (np.isfinite(row["expert_ms"]) and np.isfinite(row["policy_ms"])
                            and row["expert_ms"] > 0 and row["policy_ms"] > 0) for row in samples)):
            raise ValueError(f"Incomplete or unequal episode/timing sets for {key}/{mode}")
        total, base_success, success, lost, gained, p = pair(episodes[base], episodes[mode])
        stats[mode] = dict(
            total=total, success=success, rate=100 * success / total, delta=100 * (success - base_success) / total,
            gained=gained, lost=lost, paired_p=p, expert_mac_saved=100 * mac[mode],
            calls=len(samples), e2e=summary([r["policy_ms"] for r in samples]),
            expert=summary([r["expert_ms"] for r in samples]),
        )
        per_task[mode] = {}
        for task in tasks:
            flags = [ok for ep, ok in episodes[mode].items() if episode_task(ep) == task]
            rows = [r for r in samples if r["task"] == task]
            per_task[mode][task] = dict(
                success=sum(flags), total=len(flags), calls=len(rows), task_name=rows[0].get("task_name", task),
                e2e_ms=float(np.median([r["policy_ms"] for r in rows])),
                expert_ms=float(np.median([r["expert_ms"] for r in rows])),
            )
    for mode in modes:
        for metric in ("e2e", "expert"):
            before = stats[base][metric]["median"]
            after = stats[mode][metric]["median"]
            stats[mode][metric].update(speedup=before / after, reduction=100 * (1 - after / before))
        for task in tasks:
            item = per_task[mode][task]
            original = per_task[base][task]
            item["e2e_speedup"] = original["e2e_ms"] / item["e2e_ms"]
            item["success_delta"] = item["success"] - original["success"]
    return stats, tasks, per_task


LABELS = {"base10":"S10", "M_40":"M40", "M40_N10":"M40", "M_60":"M60", "native4":"S4",
          "N4_native_M_40":"M40\nN=4", "M40_N5":"M40\nN=5"}
COLORS = (BLACK, RED, YELLOW, GREEN, BLUE, BLACK)
MARKERS = ("o", "D", "s", "^", "P", "v")


def label(mode):
    return LABELS.get(mode, mode)


def categories(ax, modes, lines=None):
    labels = [label(m) for m in modes] if lines is None else lines
    ax.set_xticks(range(len(modes)), labels)
    ax.set_xlim(-.5, len(modes)-.5)


def values(ax, sample, *, low=0, pad=.05, fixed=None):
    high = max(sample)
    steps = fixed if fixed is not None else nice_ticks(low, high*(1+pad), zero=True)
    ticks(ax, steps)


def panel(ax, ylabel, modes, lines=None, grid="y"):
    axis(ax, grid)
    categories(ax, modes, lines)
    ax.set_ylabel(ylabel)


def latency_figure(stats):
    modes = list(stats)
    fig, (left, right) = layout(2, left=.065, bottom=.24, top=.80, gap=.082)
    median = [stats[m]["e2e"]["median"] for m in modes]
    p90 = [stats[m]["e2e"]["p90"] for m in modes]
    speed = [stats[m]["e2e"]["speedup"] for m in modes]
    x = np.arange(len(modes))
    left.bar(x-.19, median, width=.36, color=BLACK)
    left.bar(x+.19, p90, width=.36, color=RED)
    right.bar(x, speed, width=.57, color=BLACK)
    panel(left, "E2E inference latency (ms)", modes)
    panel(right, "Speedup vs. S10 (×)", modes)
    values(left, p90)
    values(right, speed, pad=.15)
    reference(right, 1)
    for i, ratio in enumerate(speed):
        right.annotate(f"{ratio:.2f}×", (i, ratio), xytext=(0,4), textcoords="offset points",
                       ha="center", va="bottom", clip_on=True)
    caption(left, "(a) Policy-call latency")
    caption(right, "(b) Median speedup vs. S10")
    legend(fig, (left, right), [("Median", BLACK), ("P90", RED)])
    return fig


def success_figure(stats):
    modes = list(stats)
    base = stats[modes[0]]["rate"]
    fig, (left, right) = layout(2, left=.059, bottom=.24, top=.80, gap=.082)
    x = np.arange(len(modes))
    rates = [stats[m]["rate"] for m in modes]
    left.bar(x, rates, width=.60, color=BLACK)
    counts = [f"{label(m).replace(chr(10), ' ')}\n{stats[m]['success']}/{stats[m]['total']}" for m in modes]
    panel(left, "Task success rate (%)", modes, counts)
    ticks(left, [0,25,50,75,100])
    reference(left, base)

    lost = [-stats[m]["lost"] for m in modes]
    gained = [stats[m]["gained"] for m in modes]
    right.bar(x, lost, width=.59, color=RED)
    right.bar(x, gained, width=.59, color=GREEN)
    panel(right, "Transitions (count)", modes)
    steps = nice_ticks(min(lost)-.2, max(gained)+.2, zero=True, integer=True)
    ticks(right, steps)
    reference(right, 0)
    caption(left, "(a) Closed-loop success")
    caption(right, "(b) Paired changes from S10")
    legend(fig, (left, right), [("Success → failure", RED), ("Failure → success", GREEN)])
    return fig


def tradeoff_figure(stats):
    fig, (ax,) = layout(left=.105, right=.945, bottom=.26, top=.79)
    axis(ax, "both")
    ax.set_xlabel("Median E2E inference latency (ms)")
    ax.set_ylabel("Task success rate (%)")
    points = {m: (r["e2e"]["median"], r["rate"]) for m,r in stats.items()}
    xs, ys = zip(*points.values())
    ticks(ax, nice_ticks(min(xs)-6, max(xs)+6), "x")
    ticks(ax, nice_ticks(min(ys)-.8, max(ys)+.8))
    ax.tick_params(axis="x", pad=9)
    reference(ax, xs[0], "x")
    reference(ax, ys[0])
    items = []
    for (mode, (x,y)), color, marker in zip(points.items(), COLORS, MARKERS, strict=True):
        ax.scatter(x,y,s=169, c=color, marker=marker, edgecolors=BLACK, linewidths=.80, zorder=5)
        if not any(u<=x and v>=y and (u<x or v>y) for u,v in points.values()):
            ax.scatter(x,y,s=365, facecolors="none", edgecolors=BLACK, linewidths=1.2, zorder=5)
        items.append((label(mode).replace("\n"," "), color, None, marker))
    legend(fig, (ax,), items)
    return fig


def _task_name(task):
    if task.startswith("libero_"):
        suite, ident = task.split(":")
        return f"{'Spatial' if suite=='libero_spatial' else 'LIBERO-10'} {ident}"
    if task.startswith("PnP"):
        return re.sub(r"([a-z])([A-Z])", r"\1 \2",task.removeprefix("PnP")).replace(" To ", " → ").lower()
    return re.sub(r"([a-z])([A-Z])", r"\1 \2",task).capitalize().replace("double door", "dbl. door")


def task_figure(tasks, stats, per_task):
    groups = [tasks[:5], tasks[5:10], tasks[10:]] if len(tasks) == 13 else [tasks[i:i+6] for i in range(0,len(tasks),6)]
    fig, axes = layout(len(groups), left=.118, right=.993, bottom=.220, top=.963,
                       gap=.103 if len(groups)==4 else .105)
    modes = list(stats)
    for index,(ax, group) in enumerate(zip(axes,groups,strict=True)):
        axis(ax,None)
        ax._coco_categorical_y = True
        ax.set_yticks(range(len(group)), [_task_name(t) for t in group])
        short = {"N4_native_M_40":"M40₄", "M40_N5":"M40₅"}
        categories(ax, modes, [short.get(mode,label(mode)) for mode in modes])
        ax.set_ylim(len(group)-.5,-.5)
        ax.tick_params(length=0,pad=5)
        for row, task in enumerate(group):
            for col, mode in enumerate(modes):
                item = per_task[mode][task]
                cell = Rectangle((col-.5,row-.5),1,1,facecolor=WHITE,edgecolor=BLACK,lw=.50)
                ax.add_patch(cell)
                ax.text(col,row,f"{item['success']}/{item['total']}\n{item['e2e_speedup']:.2f}",ha="center",va="center",
                        linespacing=.90,clip_on=True)
        group_name = (("Spatial 0–4","Spatial 5–9","LIBERO-10")[index] if len(tasks)==13
                      else f"Tasks {6*index+1}–{6*index+len(group)}")
        caption(ax,f"({chr(97+index)}) {group_name}",y=.083)
    fig.text(.5,.017,"Cells show successes / episodes (top) and median E2E speedup vs. S10 (bottom).",
             ha="center")
    return fig


def compute_figure(stats):
    fig,(ax,) = layout(left=.108,right=.957,bottom=.20,top=.79)
    modes = list(stats)
    x = np.arange(len(modes))
    items = [
        ("Expert MACs", BLACK, [r["expert_mac_saved"] for r in stats.values()]),
        ("Expert latency", RED, [r["expert"]["reduction"] for r in stats.values()]),
        ("E2E latency", YELLOW, [r["e2e"]["reduction"] for r in stats.values()]),
    ]
    for offset, (_,color,data) in zip((-.25,0,.25),items,strict=True):
        ax.bar(x+offset,data,width=.235,color=color,edgecolor=BLACK,linewidth=.40)
    panel(ax,"Reduction vs. S10 (%)",modes)
    ticks(ax,[0,25,50,75,100])
    legend(fig,(ax,),[(name,color) for name,color,_ in items])
    return fig


def libero_suite_figure(stats, tasks, per_task):
    fig, axes = layout(2,left=.059,bottom=.24,top=.93,gap=.077)
    modes = list(stats)
    for ax, (prefix,name) in zip(axes,(("libero_spatial","Spatial"),("libero_10","LIBERO-10")),strict=True):
        suite = [t for t in tasks if t.startswith(prefix+":")]
        counts = [sum(per_task[m][t]["success"] for t in suite) for m in modes]
        total = sum(per_task[modes[0]][t]["total"] for t in suite)
        rates = [n/total*100 for n in counts]
        ax.bar(range(len(modes)),rates,width=.60,color=BLACK)
        panel(ax,"Task success rate (%)",modes,[f"{label(m)}\n{n}/{total}" for m,n in zip(modes,counts,strict=True)])
        ticks(ax,[0,25,50,75,100])
        reference(ax,rates[0])
        caption(ax,f"({'a' if prefix.endswith('spatial') else 'b'}) {name}")
    return fig


def native_figure(stats, modes):
    fig, (latency_ax, success_ax) = layout(2,left=.06,bottom=.25,top=.92,gap=.080)
    latency = [stats[m]["e2e"]["median"] for m in modes]
    rates = [stats[m]["rate"] for m in modes]
    latency_ax.bar(range(len(modes)),latency,width=.58,color=BLACK)
    success_ax.bar(range(len(modes)),rates,width=.58,color=BLACK)
    panel(latency_ax,"Median E2E latency (ms)",modes)
    counts = [f"{label(m).replace(chr(10),' ')}\n{stats[m]['success']}/{stats[m]['total']}" for m in modes]
    panel(success_ax,"Task success rate (%)",modes,counts)
    values(latency_ax,latency,pad=.18)
    ticks(success_ax,[0,25,50,75,100])
    reference(latency_ax,latency[0])
    reference(success_ax,rates[0])
    for i,value in enumerate(latency):
        latency_ax.annotate(f"{value:.1f} ms · {latency[0]/value:.2f}×",(i,value),xytext=(0,5),
                            textcoords="offset points",ha="center",va="bottom",clip_on=True)
    caption(latency_ax,f"(a) Latency vs. native {label(modes[0])}")
    caption(success_ax,f"(b) Success vs. native {label(modes[0])}")
    return fig


def overview(all_stats):
    fig,(time_ax,success_ax)=layout(2,left=.063,bottom=.245,top=.795,gap=.08)
    names=["GR00T N1.6\nLIBERO","GR00T N1.6\nRoboCasa 24","Xiaomi-Robotics-1\nRoboCasa 24"]
    x = np.arange(len(names))
    for rank, (method,color,offset) in enumerate((("M40",RED,-.19),("S6",YELLOW,.19)),1):
        rows=[s[PAIRS[key][-1][rank]] for key,s in all_stats.items()]
        time_ax.bar(x+offset,[r["e2e"]["reduction"] for r in rows],width=.36,color=color,edgecolor=BLACK,linewidth=.4)
        success_ax.bar(x+offset,[r["delta"] for r in rows],width=.36,color=color,edgecolor=BLACK,linewidth=.4)
    panel(time_ax,"E2E latency reduction (%)",names,names)
    panel(success_ax,"Success rate Δ (pp)",names,names)
    ticks(time_ax,[0,10,20,30,40])
    ticks(success_ax,[-10,-5,0,5,10])
    reference(success_ax,0)
    caption(time_ax,"(a) Median E2E inference vs. S10")
    caption(success_ax,"(b) Closed-loop success vs. S10")
    legend(fig,(time_ax,success_ax),[("M40 (10-step)",RED),("S6",YELLOW)])
    return fig


def write_pair(key, episodes, output):
    title, folder, _, _, modes = PAIRS[key]
    out = output / folder
    stats, tasks, per_task = collect(key, episodes)
    figures = [
        latency_figure(stats),success_figure(stats),tradeoff_figure(stats),task_figure(tasks,stats,per_task),
        compute_figure(stats),action_error_figure(key,title),
    ]
    for (stem,_), fig in zip(CHARTS,figures,strict=True):
        save(fig,out/stem)
    if key == "groot-libero":
        stem="09_libero_suite_success"
        figure=libero_suite_figure(stats,tasks,per_task)
    else:
        stem="09_native_baseline"
        figure=native_figure(stats,modes[3:])
    save(figure,out/stem)
    return stats


def render(output):
    from plot_coco_maps import render_maps
    from plot_pi05_reference import render_reference

    episodes=records()
    all_stats={key:write_pair(key,episodes[key],output) for key in PAIRS}
    save(overview(all_stats),output/"comparison_overview")
    render_reference(output/"pi05-libero-reference")
    render_maps(output)
    for _,folder,_,_,_ in PAIRS.values():
        pages=sorted((output/folder).glob("[0-9][0-9]_*.pdf"))
        if len(pages)!=9:
            raise ValueError(f"Found {len(pages)} pages for {folder}, expected 9")
        subprocess.run(["pdfunite",*map(str,pages),str(output/folder/"plots.pdf")],check=True)
    write_report(output/"coco_style_validation.json")


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=FIG)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(prefix=".coco-",dir=args.output.parent) as temp:
        stage=Path(temp)
        render(stage)
        assets={path.relative_to(stage) for path in stage.rglob("*") if path.suffix in (".png",".pdf",".json")}
        if args.output == FIG:
            existing={path.relative_to(FIG) for path in FIG.rglob("*") if path.suffix in (".png",".pdf")}
            if existing-assets:
                raise ValueError(f"Existing figures omitted from regeneration: {sorted(existing-assets)}")
        for asset in sorted(assets):
            dest=args.output/asset
            dest.parent.mkdir(parents=True,exist_ok=True)
            (stage/asset).replace(dest)
    print(f"Exported {len(assets)-1} PNG/PDF assets to {args.output}")


if __name__ == "__main__":
    main()
