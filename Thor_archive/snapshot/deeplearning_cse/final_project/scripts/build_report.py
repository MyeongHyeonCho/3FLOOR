#!/usr/bin/env python3
"""Render measured VLA latency data as publication figures and an offline report.

No model execution or CUDA access. Input schema is documented in --help and the
module's normalize_result function. Missing measurements are never synthesized.
"""
from __future__ import annotations

import argparse
import base64
import csv
import html
import io
import json
import math
import re
import textwrap
from collections import defaultdict
from datetime import datetime, timezone, timedelta
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import colors as mcolors
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PALETTE = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#6D5ACF", "#708090"]
MUTED = "#8A9AA7"
INK = "#153047"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10.5,
    "axes.titlesize": 14, "axes.titleweight": "bold", "axes.labelsize": 11,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#C4CDD5", "axes.labelcolor": INK,
    "text.color": INK, "xtick.color": INK, "ytick.color": INK,
    "grid.color": "#DEE5EC", "grid.linewidth": 0.7,
    "figure.facecolor": "white", "axes.facecolor": "white",
    "savefig.facecolor": "white", "svg.fonttype": "none", "pdf.fonttype": 42,
    "legend.frameon": False, "lines.linewidth": 2,
})


def esc(value):
    return html.escape(str(value), quote=True)


def slug(value):
    return re.sub(r"[^a-zA-Z0-9_-]+", "_", str(value)).strip("_") or "model"


def finite(value):
    try:
        x = float(value)
        return x if math.isfinite(x) and x >= 0 else None
    except (ValueError, TypeError):
        return None


def samples(value):
    if not isinstance(value, (list, tuple, np.ndarray)):
        return np.array([], dtype=float)
    return np.array([x for v in value if (x := finite(v)) is not None], dtype=float)


def fmt(value, digits=2):
    x = finite(value)
    return f"{x:,.{digits}f}" if x is not None else "—"


def summary(values):
    a = samples(values)
    if not len(a):
        return {}
    out = dict(n=len(a), mean=float(a.mean()), median=float(np.median(a)),
               p90=float(np.percentile(a, 90)), p95=float(np.percentile(a, 95)),
               p99=float(np.percentile(a, 99)), minimum=float(a.min()),
               maximum=float(a.max()), std=float(a.std(ddof=1)) if len(a) > 1 else 0.)
    if len(a) >= 10:
        rng = np.random.default_rng(20261024)
        bootstrap = np.median(rng.choice(a, size=(2000, len(a)), replace=True), axis=1)
        out["median_ci95"] = [float(x) for x in np.percentile(bootstrap, [2.5, 97.5])]
    return out


def normalize_result(raw, path):
    model = raw.get("model", {})
    if isinstance(model, str):
        model = {"id": slug(model), "label": model}
    model.setdefault("id", path.stem)
    model.setdefault("label", model["id"])
    raw["model"] = model
    raw.setdefault("metadata", {})
    raw.setdefault("end_to_end", {})
    raw.setdefault("status", "measured" if raw["end_to_end"].get("wall_ms") else "pending")
    raw["source_file"] = str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)
    raw["_warnings"] = []
    for metric in ("wall_ms", "device_ms"):
        original = raw["end_to_end"].get(metric, [])
        if isinstance(original, list) and len(samples(original)) != len(original):
            raw["_warnings"].append(f"{metric}: 유효하지 않은 관측 {len(original) - len(samples(original))}개를 통계에서 제외했습니다.")
    for key in ("hierarchy", "coarse_hierarchy"):
        root = raw.get(key)
        if root:
            check_tree(root, raw["_warnings"], key)
    raw["_stats"] = {key: summary(raw["end_to_end"].get(key, [])) for key in ("wall_ms", "device_ms")}
    evidence_files = {"pi05": ("pi05_architecture.json", "pi05_cpu_load_validation.json"),
                      "groot_n17": ("groot_architecture.json", "groot_cpu_validation.json")}
    if model["id"] in evidence_files:
        evidence = {}
        for kind, filename in zip(("architecture", "cpu_validation"), evidence_files[model["id"]]):
            source = ROOT/"research"/filename
            if source.exists():
                evidence[kind] = json.loads(source.read_text())
                evidence[kind+"_source_file"] = str(source.relative_to(ROOT))
        if evidence:
            raw["configuration_evidence"] = evidence
    return raw


def check_tree(node, warnings, parent=""):
    name = str(node.get("name", "unnamed"))
    route = f"{parent}/{name}" if parent else name
    value = finite(node.get("inclusive_ms"))
    children = node.get("children", [])
    child_sum = sum(finite(x.get("inclusive_ms")) or 0 for x in children)
    if value is None:
        warnings.append(f"계층 {route}: 유효한 inclusive_ms가 없습니다.")
    elif child_sum > value + max(.03, .005 * value):
        warnings.append(f"계층 {route}: 자식 합 {child_sum:.3f} ms가 부모 {value:.3f} ms보다 큽니다. 이 구간은 가산 분해로 표시하지 않습니다.")
    exclusive = finite(node.get("exclusive_ms"))
    if value is not None and exclusive is not None and abs(exclusive + child_sum - value) > max(.03, .005 * value):
        warnings.append(f"계층 {route}: 명시된 exclusive와 자식 합이 inclusive에 일치하지 않습니다. 분할 막대에는 부모−자식 합으로 계산한 residual을 사용합니다.")
    for child in children:
        check_tree(child, warnings, route)


def get_parts(node):
    """Return an additive immediate-child partition, or None for overlap."""
    total = finite(node.get("inclusive_ms")) or 0
    children = [(str(c.get("name", "unnamed")), finite(c.get("inclusive_ms")) or 0, c) for c in node.get("children", [])]
    child_sum = sum(v for _, v, _ in children)
    if child_sum > total + max(.03, total * .005):
        return None
    # Tiny timer rounding excess is shown, never hidden as a negative residual.
    residual = max(0., total - child_sum)
    parts = [(n, v, c) for n, v, c in children if v > 0]
    if residual > 1e-9:
        parts.append(("Parent residual", residual, None))
    return parts


def tidy_ax(ax, xlabel=None, ylabel=None):
    ax.grid(axis="x", alpha=.65)
    ax.set_axisbelow(True)
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)


class Renderer:
    def __init__(self, output, plots):
        self.output = output
        self.plots = plots
        plots.mkdir(parents=True, exist_ok=True)
        output.parent.mkdir(parents=True, exist_ok=True)
        self.figures = []
        self.exports = []

    def save(self, fig, key, title, caption, model_id="overview"):
        key = slug(key)
        paths = {}
        for extension in ("png", "svg", "pdf"):
            target = self.plots / f"{key}.{extension}"
            fig.savefig(target, dpi=190, bbox_inches="tight", pad_inches=.22)
            paths[extension] = str(target.relative_to(ROOT)) if target.is_relative_to(ROOT) else str(target)
        buffer = io.BytesIO()
        fig.savefig(buffer, format="svg", bbox_inches="tight", pad_inches=.22)
        svg = buffer.getvalue().decode()
        svg = svg[svg.find("<svg"):]
        svg = re.sub(r'<\?xml[^>]*\?>', '', svg)
        self.figures.append(dict(key=key, title=title, caption=caption, model_id=model_id, svg=svg, files=paths))
        self.exports.append({k: v for k, v in self.figures[-1].items() if k != "svg"})
        plt.close(fig)

    def make_comparison(self, models):
        measured = [m for m in models if m["_stats"]["wall_ms"]]
        if not measured:
            return
        fig, axes = plt.subplots(1, 2, figsize=(13.6, 5), gridspec_kw={"width_ratios": [1, 1.35]})
        rng = np.random.default_rng(7)
        for i, m in enumerate(measured):
            a = samples(m["end_to_end"].get("wall_ms", []))
            color = PALETTE[i % len(PALETTE)]
            axes[0].boxplot([a], positions=[i], widths=.42, patch_artist=True, showfliers=False,
                boxprops={"facecolor": color, "alpha": .22, "edgecolor": color},
                medianprops={"color": color, "linewidth": 2.5}, whiskerprops={"color": color}, capprops={"color": color})
            axes[0].scatter(i + rng.uniform(-.13, .13, len(a)), a, s=21, alpha=.65, color=color, edgecolors="none", zorder=3)
            axes[0].annotate(f"median {np.median(a):.2f} ms\nn = {len(a)}", (i, a.max()), xytext=(0, 12), textcoords="offset points", ha="center", fontsize=9, color=color)
            ordered = np.sort(a)
            axes[1].step(ordered, np.arange(1, len(a) + 1) / len(a), where="post", color=color, label=m["model"]["label"])
        axes[0].set_xticks(range(len(measured)), [m["model"]["label"] for m in measured])
        axes[0].set_ylabel("Synchronized host wall time (ms)")
        axes[0].set_title("End-to-end latency · raw observations")
        axes[0].margins(y=.23)
        axes[0].grid(axis="y", alpha=.65)
        axes[1].set_title("Empirical cumulative distribution")
        axes[1].set_xlabel("Synchronized host wall time (ms)")
        axes[1].set_ylabel("Fraction of observed requests")
        axes[1].yaxis.set_major_formatter(PercentFormatter(1))
        axes[1].set_ylim(0, 1.04)
        axes[1].grid(alpha=.6)
        axes[1].legend(loc="lower right")
        fig.tight_layout(w_pad=3)
        self.save(fig, "overview_wall_distribution_ecdf", "실측 latency 분포와 ECDF",
            "기준 측정의 동기화된 host wall time. 점 하나는 inference 한 번이며 ECDF는 실측 관측의 누적 비율입니다. 모델별 입력·정밀도·denoising 설정이 다르면 순수 모델 속도 순위로 해석할 수 없습니다. Box는 Q1–Q3, 중앙선은 median, whisker는 1.5×IQR 범위 내 관측입니다.")

        fig, ax = plt.subplots(figsize=(11.8, max(3.8, .95 * len(measured) + 1.5)))
        yy = np.arange(len(measured))
        for i, m in enumerate(measured):
            stat = m["_stats"]["wall_ms"]
            color = PALETTE[i % len(PALETTE)]
            ax.barh(i, stat["median"], height=.5, color=color, alpha=.88)
            ax.plot([stat["minimum"], stat["p95"]], [i, i], "|-", color=INK, markersize=10, linewidth=1.4)
            ax.text(stat["p95"] + max(x["_stats"]["wall_ms"]["p95"] for x in measured) * .022, i,
                    f"median {stat['median']:.2f} · p95 {stat['p95']:.2f} ms", va="center", fontsize=10)
        ax.set_yticks(yy, [m["model"]["label"] for m in measured])
        ax.invert_yaxis()
        ax.set_xlim(0, max(m["_stats"]["wall_ms"]["p95"] for m in measured) * 1.58)
        ax.set_title("Baseline latency · median and observed tail")
        tidy_ax(ax, "Synchronized host wall time (ms)")
        fig.tight_layout()
        self.save(fig, "overview_baseline_comparison", "기준 latency 비교",
            "막대는 median, 검은 구간은 관측 minimum–p95입니다. 신뢰구간이 아닙니다. p95·p99는 NumPy 선형 보간의 표본 분위수이며 작은 표본에서는 tail 추정이 불안정합니다.")

    def make_model(self, m):
        mid, label = m["model"]["id"], m["model"]["label"]
        if m.get("configuration_evidence"):
            self.make_architecture(m)
        wall = samples(m["end_to_end"].get("wall_ms", []))
        device = samples(m["end_to_end"].get("device_ms", []))
        if len(wall):
            fig, ax = plt.subplots(figsize=(12, 4.6))
            ax.plot(np.arange(1, len(wall) + 1), wall, "o-", ms=4, color=PALETTE[0], label="Baseline host wall")
            if len(device):
                ax.plot(np.arange(1, len(device) + 1), device, "s-", ms=3.5, color=PALETTE[1], label="Baseline CUDA-stream span")
            ax.axhline(np.median(wall), ls="--", color=PALETTE[0], alpha=.5, label="Wall median")
            ax.set_title(f"{label} · measured request sequence")
            ax.set_xlabel("Measured inference index (after warmup)")
            ax.set_ylabel("Latency (ms)")
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
            ax.grid(alpha=.6)
            ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(.5, -.18))
            fig.tight_layout()
            self.save(fig, f"{mid}_request_sequence", "반복 측정 안정성", "실행 순서대로 표시한 기준 측정입니다. CUDA event span에는 stream의 launch gap이 포함될 수 있으며 순수 GPU kernel 실행시간과 다릅니다. host/device 차이는 host 전용 작업만을 정확히 분리한 값이 아닙니다.", mid)
        if m.get("coarse_hierarchy") or m.get("hierarchy"):
            self.make_stage(m)
        if m.get("hierarchy"):
            self.make_icicle(m)
        if m.get("steps"):
            self.make_steps(m)
        if m.get("denoise_heatmap"):
            self.make_heatmap(m, m["denoise_heatmap"])
        if m.get("layers"):
            self.make_layers(m)
        if m.get("operators"):
            self.make_operators(m)
        if m.get("sweeps"):
            self.make_sweeps(m)
        if len(wall) and samples(m.get("profiling", {}).get("wall_ms", [])).size:
            self.make_overhead(m)
        if len(wall) and samples(m.get("end_to_end_repeat", {}).get("wall_ms", [])).size:
            self.make_drift(m)

    def make_architecture(self, m):
        evidence = m["configuration_evidence"]
        arch = evidence.get("architecture", {})
        cpu = evidence.get("cpu_validation", {})
        case = cpu.get("case", {})
        if not arch or not case:
            return
        mid = m["model"]["id"]
        if mid == "pi05":
            def find_node(node, name):
                if node.get("name") == name:
                    return node
                for child in node.get("children", []):
                    found = find_node(child, name)
                    if found:
                        return found
                return {}
            hierarchy = arch.get("hierarchy", {})
            vision = find_node(hierarchy, "SigLIP_encoder")
            language = find_node(hierarchy, "VLM_prefill")
            action = find_node(hierarchy, "action_transformer")
            boxes = [
                ("Observation + preprocessing", f"{case.get('active_cameras','?')} active cameras / {case.get('computed_image_slots','?')} computed slots\n{case.get('image_shape_each',['?'])[-2:]} pixels per slot\nDROID transforms + tokenization"),
                ("SigLIP vision encoder", f"{vision.get('layers','?')} blocks × {case.get('computed_image_slots','?')} slot forwards\nHidden width {vision.get('hidden','?')}\n{case.get('vision_tokens_total','?')} total visual tokens"),
                ("Gemma language prefix", f"{language.get('layers','?')} blocks · width {language.get('hidden','?')}\nPadded prefix {case.get('prefix_padded_length','?')} tokens\nOne prefill; cache reused"),
                ("Conditioning + noisy action", f"Action width {case.get('model_action_dim','?')} → {action.get('hidden','?')}\nSinusoidal time embedding + MLP\nAdaptive RMSNorm conditioning"),
                ("Flow-matching action expert", f"{action.get('layers','?')} blocks × {case.get('steps','?')} denoise steps\n{case.get('action_horizon','?')} action queries\nEuler update outside step function"),
                ("Action chunk + postprocessing", f"Model output {case.get('action_horizon','?')} × {case.get('model_action_dim','?')}\nRobot output {case.get('action_horizon','?')} × {case.get('robot_action_dim','?')}\nD2H + unnormalization"),
            ]
        else:
            schedule = arch.get("dit_block_schedule", {})
            boxes = [
                ("Observation + preprocessing", f"{case.get('num_cameras','?')} camera × {case.get('history_frames','?')} history frames\nProcessor crop {case.get('processor_crop_resolution','?')}\nNative normalization + chat template"),
                ("Qwen3-VL vision encoder", f"{cpu.get('vision_transformer_blocks','?')} blocks + spatial / deep-stack mergers\n{case.get('vision_patch_tokens_total_batch','?')} patch tokens\nMerged image tokens {case.get('image_tokens_per_sample','?')}"),
                ("Retained language backbone", f"{cpu.get('language_transformer_blocks','?')} retained decoder blocks\nSequence {case.get('vlm_sequence_length','?')} tokens\nOfficial logits projection retained"),
                ("VL + state conditioning", f"{cpu.get('vl_adapter_transformer_blocks','?')} VL adapter blocks\nEmbodiment-indexed state encoder\nState + action queries: {schedule.get('query_tokens','?')}"),
                ("Flow-matching DiT", f"{cpu.get('diffusion_transformer_blocks','?')} blocks × {case.get('steps','?')} steps\nHidden width {schedule.get('hidden_width','?')}\nAlternating self / cross attention"),
                ("Action chunk + postprocessing", f"Padded output {case.get('action_horizon','?')} × {case.get('padded_action_dim','?')}\nAction decode + Euler per step\nD2H + native robot transforms"),
            ]
        from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
        fig, ax = plt.subplots(figsize=(14.8, 6.8))
        ax.set_xlim(0, 15)
        ax.set_ylim(0, 6)
        ax.axis("off")
        positions = [(0.25,3.35),(5.2,3.35),(10.15,3.35),(0.25,.6),(5.2,.6),(10.15,.6)]
        for i, ((title, body), (x,y)) in enumerate(zip(boxes, positions)):
            color = PALETTE[i % len(PALETTE)]
            ax.add_patch(FancyBboxPatch((x,y),4.55,2.05,boxstyle="round,pad=0.03,rounding_size=.12",linewidth=1.2,edgecolor=color,facecolor=mcolors.to_rgba(color,.075)))
            ax.text(x+.22,y+1.68,f"{i+1:02d}  {title}",fontweight="bold",fontsize=10.5,color=color,va="center")
            ax.text(x+.22,y+1.15,body,fontsize=9.6,linespacing=1.9,va="top")
            if i in (0,1,3,4):
                ax.add_patch(FancyArrowPatch((x+4.6,y+1),(x+4.9,y+1),arrowstyle="-|>",mutation_scale=13,color=MUTED,linewidth=1.4))
        ax.add_patch(FancyArrowPatch((12.4,3.25),(2.5,2.78),connectionstyle="angle,angleA=-90,angleB=0,rad=12",arrowstyle="-|>",mutation_scale=13,color=MUTED,linewidth=1.4))
        ax.text(.25,5.87,f"{m['model']['label']} · source-verified execution topology",fontsize=17,fontweight="bold")
        ax.text(.25,5.55,"STATIC CONFIGURATION / CPU LOAD VALIDATION · box size and arrow length do not encode latency",fontsize=9.5,color="#687e90")
        fig.tight_layout()
        self.save(fig,f"{mid}_static_architecture","소스·CPU 검증 기반 실행 구조 (latency 아님)",
            "공식 소스·checkpoint 설정과 CPU strict-load/전처리 검증에서 확인한 구조입니다. 박스 크기와 화살표 길이는 시간이나 비중을 나타내지 않습니다. GPU latency 관측이 없는 상태에서도 검증 가능한 구조 정보이며 실제 inference latency는 별도 GPU 측정 후에만 표시합니다.",mid)

    def make_static_comparison(self, models):
        rows=[]
        for m in models:
            evidence=m.get("configuration_evidence", {})
            cpu=evidence.get("cpu_validation", {})
            count=finite(cpu.get("parameter_count"))
            if not count:
                continue
            dtype_counts=cpu.get("parameter_elements_by_dtype", {})
            if not dtype_counts and cpu.get("dtype") in ("torch.bfloat16", "bfloat16"):
                dtype_counts={"bfloat16":count}
            dtype_bytes={"float32":4,"bfloat16":2,"float16":2,"float64":8}
            byte_count=sum(float(n)*dtype_bytes.get(dtype.replace('torch.',''),0) for dtype,n in dtype_counts.items())
            rows.append((m,count,byte_count,dtype_counts))
        if not rows:
            return
        fig,axes=plt.subplots(1,2,figsize=(12.8,4.7))
        names=[m["model"]["label"] for m,_,_,_ in rows]
        for i,(_,count,byte_count,dtypes) in enumerate(rows):
            axes[0].bar(i,count/1e9,color=PALETTE[i%len(PALETTE)],width=.55)
            axes[0].text(i,count/1e9+.045,f"{count/1e9:.4f} B",ha="center",fontsize=10)
            if byte_count:
                axes[1].bar(i,byte_count/2**30,color=PALETTE[i%len(PALETTE)],width=.55)
                axes[1].text(i,byte_count/2**30+.09,f"{byte_count/2**30:.3f} GiB",ha="center",fontsize=10)
        for ax in axes:
            ax.set_xticks(range(len(names)),names)
            ax.margins(y=.18)
            ax.grid(axis="y",alpha=.6)
            ax.set_axisbelow(True)
        axes[0].set_title("Materialized inference parameters")
        axes[0].set_ylabel("Billion parameter elements")
        axes[1].set_title("Parameter tensor storage only")
        axes[1].set_ylabel("Derived parameter bytes (GiB = 2³⁰ bytes)")
        fig.suptitle("CPU-validated static configuration · not latency or peak runtime memory",fontsize=14,fontweight="bold")
        fig.tight_layout()
        self.save(fig,"overview_static_parameter_storage","실제 로딩된 파라미터와 dtype 기반 저장량 (latency 아님)",
            "CPU에서 실제 checkpoint를 strict-load한 모델의 parameter element 수입니다. 오른쪽은 dtype별 원소 수×원소 byte 크기로 계산한 파라미터 저장량이며 GPU peak memory, KV cache, activation, allocator reserve, checkpoint 파일 크기와 다릅니다. 파라미터 수만으로 실행 속도를 추정할 수 없습니다.")

    def make_drift(self, m):
        first=samples(m["end_to_end"].get("wall_ms",[]))
        last=samples(m["end_to_end_repeat"].get("wall_ms",[]))
        fig,ax=plt.subplots(figsize=(11.5,4.4))
        for i,(label,a) in enumerate([("Initial baseline",first),("Repeated baseline after sweeps",last)]):
            x=np.arange(1,len(a)+1)
            ax.plot(x,a,"o-",ms=3.5,color=PALETTE[i],label=f"{label} (median {np.median(a):.2f} ms, n={len(a)})")
        ax.set_title(f"{m['model']['label']} · baseline repeat / drift check")
        ax.set_xlabel("Within-pass inference index (passes occurred at different times)")
        ax.set_ylabel("Synchronized host wall time (ms)")
        ax.grid(alpha=.6)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.legend(loc="upper center",bbox_to_anchor=(.5,-.19),ncol=2,fontsize=9)
        fig.tight_layout()
        self.save(fig,f"{m['model']['id']}_baseline_repeat","실험 전후 baseline 재측정",
            "최초 baseline과 sweep 이후 같은 native 설정으로 복원한 baseline을 표시합니다. x축은 각 pass 안의 반복 번호이며 두 선은 동시 측정이 아닙니다. 온도·clock·캐시·시간 경과에 따른 drift 가능성을 확인하는 자료입니다.",m["model"]["id"])

    def make_stage(self, m):
        coarse = bool(m.get("coarse_hierarchy"))
        root = m.get("coarse_hierarchy") or m["hierarchy"]
        tier = "Coarse method instrumentation" if coarse else "Detailed instrumentation"
        parts = get_parts(root)
        if parts is None or not parts:
            return
        total = finite(root.get("inclusive_ms")) or 0
        fig, axes = plt.subplots(2, 1, figsize=(12, max(5.8, len(parts) * .38 + 3)), gridspec_kw={"height_ratios": [1, max(2, len(parts) * .38)]})
        left = 0
        for i, (name, val, _) in enumerate(parts):
            color = MUTED if name == "Parent residual" else PALETTE[i % len(PALETTE)]
            axes[0].barh(0, val, left=left, height=.6, color=color, edgecolor="white", linewidth=1.5)
            if total > 0 and val / total >= .085:
                axes[0].text(left + val / 2, 0, f"{val:.1f} ms\n{val / total:.1%}", ha="center", va="center", color="white", fontsize=9)
            left += val
        axes[0].set_yticks([])
        axes[0].set_xlim(0, max(total, left) * 1.01)
        axes[0].set_title(f"{m['model']['label']} · top-level stream-span decomposition\n{tier}")
        tidy_ax(axes[0], "Instrumented CUDA-stream span (ms; includes launch gaps)")
        ordered = sorted(enumerate(parts), key=lambda it: -it[1][1])
        for y, (i, (name, val, _)) in enumerate(ordered):
            color = MUTED if name == "Parent residual" else PALETTE[i % len(PALETTE)]
            axes[1].barh(y, val, height=.63, color=color)
            axes[1].text(val + total * .012, y, f"{val:.3f} ms  ·  {val / total:.1%}" if total else f"{val:.3f} ms", va="center", fontsize=9)
        axes[1].set_yticks(range(len(parts)), [textwrap.fill(p[1][0], 40) for p in ordered])
        axes[1].invert_yaxis()
        axes[1].set_xlim(0, max(v for _, v, _ in parts) + total * .25)
        tidy_ax(axes[1], "Mean inclusive stream span per inference (ms)")
        fig.tight_layout(h_pad=2)
        self.save(fig, f"{m['model']['id']}_stage_partition", "상위 단계별 가산 분해",
            f"{'Coarse method' if coarse else 'Detailed'} instrumentation root 평균 {total:.3f} ms를 직접 자식 구간과 parent residual로 분해했습니다. 분모는 기준 wall latency나 다른 계측 pass가 아닙니다. Residual은 부모 span−직접 자식 span 합이며 host launch gap·계측 경계·계측되지 않은 실행이 포함될 수 있습니다.", m["model"]["id"])

    def make_icicle(self, m):
        root = m["hierarchy"]
        total = finite(root.get("inclusive_ms")) or 0
        if not total or get_parts(root) is None:
            return
        boxes, maxdepth = [], 0
        def walk(node, offset, depth, color_index):
            nonlocal maxdepth
            value = finite(node.get("inclusive_ms")) or 0
            boxes.append((offset, value, depth, str(node.get("name", "unnamed")), color_index, False))
            maxdepth = max(maxdepth, depth)
            parts = get_parts(node)
            if parts is None or not node.get("children"):
                return
            x = offset
            for i, (name, val, child) in enumerate(parts):
                ci = i if depth == 0 else color_index
                if child is not None:
                    walk(child, x, depth + 1, ci)
                elif val > 0:
                    boxes.append((x, val, depth + 1, "Residual", ci, True))
                    maxdepth = max(maxdepth, depth + 1)
                x += val
        walk(root, 0, 0, 0)
        fig, ax = plt.subplots(figsize=(15, max(4.5, .72 * (maxdepth + 1) + 1.6)))
        for x, value, depth, name, ci, residual in boxes:
            base = MUTED if residual else PALETTE[ci % len(PALETTE)]
            color = np.array(mcolors.to_rgb(base))
            color = color * (1 - min(depth * .05, .3)) + min(depth * .05, .3)
            ax.barh(depth, value, left=x, height=.9, color=color, edgecolor="white", linewidth=.7, alpha=.6 if residual else 1)
            ratio = value / total
            if ratio >= .043:
                width = max(5, int(ratio * 130))
                short = textwrap.shorten(name, width=width, placeholder="…")
                ax.text(x + value / 2, depth, f"{short}\n{value:.2f} ms", ha="center", va="center", color="white" if not residual else INK, fontsize=8.2, clip_on=True)
        ax.set_yticks(range(maxdepth + 1), [f"Depth {i}" for i in range(maxdepth + 1)])
        ax.invert_yaxis()
        ax.set_xlim(0, total)
        ax.set_xlabel("Additive latency partition (ms) · layout order is NOT a chronological trace")
        ax.set_title(f"{m['model']['label']} · hierarchical inclusive spans", loc="left")
        fig.tight_layout()
        self.save(fig, f"{m['model']['id']}_hierarchy_icicle", "계층별 비례 면적 지도",
            "가로 폭은 instrumented CUDA-stream span에 비례합니다. 각 깊이에서 자식과 residual을 부모 폭 안에 배치했으며 x축 배치는 실제 실행 timestamp를 나타내지 않습니다. 서로 다른 깊이의 값을 합산하지 마세요. 작은 구간의 정확한 이름과 값은 아래 확장 가능한 계층에서 확인할 수 있습니다.", m["model"]["id"])

    def make_steps(self, m):
        steps = m["steps"]
        metric = "device_ms" if any(finite(s.get("device_ms")) is not None for s in steps) else "wall_ms"
        valid = [s for s in steps if finite(s.get(metric)) is not None]
        if not valid:
            return
        values = [float(s[metric]) for s in valid]
        fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.6), gridspec_kw={"width_ratios": [1.5, 1]})
        positions = np.arange(len(valid))
        axes[0].bar(positions, values, color=PALETTE[0], alpha=.9, width=.7)
        axes[0].set_xticks(positions, [str(s.get("index", i)) for i, s in enumerate(valid)])
        axes[0].set_xlabel("Denoising step index (as recorded)")
        axes[0].set_ylabel("Mean instrumented span (ms)" if metric == "device_ms" else "Mean host wall time (ms)")
        axes[0].set_title("Denoising iterations")
        axes[0].grid(axis="y", alpha=.6)
        axes[0].set_axisbelow(True)
        axes[1].plot(positions, np.cumsum(values), "o-", color=PALETTE[1], ms=5)
        axes[1].set_xticks(positions, [str(s.get("index", i)) for i, s in enumerate(valid)])
        axes[1].set_xlabel("Denoising step index")
        axes[1].set_ylabel("Sum of recorded sequential step spans (ms)")
        axes[1].set_title("Cumulative denoising span")
        axes[1].grid(alpha=.6)
        fig.suptitle(m["model"]["label"], fontsize=15, fontweight="bold")
        fig.tight_layout()
        self.save(fig, f"{m['model']['id']}_denoising_steps", "Denoising 반복별 비용",
            "계측된 각 반복 구간의 평균입니다. GR00T의 step 계측은 DiT transformer만 포함하며 action encoder/decoder와 Euler update는 제외합니다. π0.5는 denoise_step 함수이며 바깥 Euler update는 제외합니다. 따라서 두 모델의 step 계측 범위가 다릅니다. 누적 곡선은 기록된 순차 구간만 합하며 VLM prefix·입출력 처리 등을 포함하지 않습니다.", m["model"]["id"])
        if all(s.get("layers") for s in valid) and not m.get("denoise_heatmap"):
            names = list(dict.fromkeys(str(l["name"]) for s in valid for l in s["layers"]))
            matrix = []
            for s in valid:
                lookup = {str(l["name"]): finite(l.get("device_ms")) for l in s["layers"]}
                matrix.append([lookup.get(n) for n in names])
            self.make_heatmap(m, {"rows": [str(s.get("index", i)) for i, s in enumerate(valid)], "columns": names, "device_ms": matrix})

    def make_heatmap(self, m, heat):
        rows, cols, data = heat.get("rows", []), heat.get("columns", []), heat.get("device_ms", [])
        if not rows or not cols or len(data) != len(rows) or any(len(r) != len(cols) for r in data):
            return
        a = np.array([[finite(x) if finite(x) is not None else np.nan for x in row] for row in data])
        if not np.isfinite(a).any():
            return
        fig, ax = plt.subplots(figsize=(min(22, max(11, len(cols) * .34)), max(4.5, len(rows) * .43 + 2.4)))
        cmap = plt.get_cmap("viridis").copy()
        cmap.set_bad("#EDF0F5")
        im = ax.imshow(np.ma.masked_invalid(a), cmap=cmap, aspect="auto", interpolation="nearest", vmin=0)
        ax.set_xticks(np.arange(len(cols)), [textwrap.shorten(str(x), 40) for x in cols], rotation=60, ha="right", fontsize=8)
        ax.set_yticks(np.arange(len(rows)), rows)
        ax.set_xlabel("Profiled layer / component")
        ax.set_ylabel("Denoising step")
        ax.set_title(f"{m['model']['label']} · denoising step × layer span")
        fig.colorbar(im, ax=ax, label="Mean instrumented CUDA-stream span (ms)", shrink=.85)
        if a.size <= 150:
            vmax = np.nanmax(a)
            for y in range(len(rows)):
                for x in range(len(cols)):
                    if np.isfinite(a[y, x]):
                        ax.text(x, y, f"{a[y,x]:.2f}", ha="center", va="center", fontsize=7.8, color="white" if a[y,x] < vmax * .55 else INK)
        fig.tight_layout()
        self.save(fig, f"{m['model']['id']}_denoise_layer_heatmap", "Denoising step × layer heatmap",
            "같은 색 척도로 반복 step과 layer의 instrumented stream span을 비교합니다. 회색은 관측 누락이며 0이 아닙니다. nested layer가 포함되면 셀 전체의 합은 end-to-end latency가 아닙니다.", m["model"]["id"])

    def make_layers(self, m):
        valid = [l for l in m["layers"] if finite(l.get("device_ms", l.get("inclusive_ms"))) is not None]
        if not valid:
            return
        valid.sort(key=lambda l: -float(l.get("device_ms", l.get("inclusive_ms", 0))))
        selected = valid[:24]
        groups = list(dict.fromkeys(str(l.get("group", "Layer")) for l in selected))
        fig, ax = plt.subplots(figsize=(13.5, max(4.7, .36 * len(selected) + 1.6)))
        maxval = max(float(l.get("device_ms", l.get("inclusive_ms", 0))) for l in selected)
        for i, l in enumerate(selected):
            val = float(l.get("device_ms", l.get("inclusive_ms", 0)))
            group = str(l.get("group", "Layer"))
            ax.barh(i, val, color=PALETTE[groups.index(group) % len(PALETTE)], height=.7)
            calls = l.get("calls")
            text = f"{val:.3f}"
            if calls is not None:
                text += f"  ({calls:g} calls)" if isinstance(calls, (int, float)) else f"  ({calls} calls)"
            ax.text(val + maxval * .013, i, text, va="center", fontsize=8.5)
        ax.set_yticks(range(len(selected)), [textwrap.shorten(str(l.get("name", "unknown")), 78) for l in selected], fontsize=8.5)
        ax.invert_yaxis()
        ax.set_xlim(0, maxval * 1.4)
        ax.set_title(f"{m['model']['label']} · top {len(selected)} inclusive layer spans")
        tidy_ax(ax, "Mean inclusive instrumented CUDA-stream span per inference (ms)")
        from matplotlib.patches import Patch
        ax.legend(handles=[Patch(color=PALETTE[i % len(PALETTE)], label=g) for i, g in enumerate(groups)], loc="upper right", fontsize=8)
        fig.tight_layout()
        self.save(fig, f"{m['model']['id']}_top_inclusive_layers", "Inclusive layer 비용 순위",
            "상위 24개 이하의 계측된 layer span을 내림차순으로 표시합니다. 호출이 여러 번 발생한 layer는 기록된 inference당 합산값입니다. 부모와 자식 layer를 동시에 포함할 수 있으므로 막대들을 합산하거나 전체 latency 비율로 해석하지 마세요.", m["model"]["id"])

    def make_operators(self, m):
        # The profiler input is grouped by shape, so operator names can repeat.
        # Aggregate those records by name for the Pareto figure; full shape-level
        # records remain in embedded original JSON and the profiler exports.
        grouped = defaultdict(lambda:{"self_cuda_ms":0.,"calls":0})
        for operator in m["operators"]:
            val=finite(operator.get("self_cuda_ms"))
            if val is not None and val>0:
                name=str(operator.get("name","unknown"))
                grouped[name]["self_cuda_ms"]+=val
                grouped[name]["calls"]+=operator.get("calls",0)
        valid = [{"name":name,**entry} for name,entry in grouped.items()]
        if not valid:
            return
        valid.sort(key=lambda o: -float(o["self_cuda_ms"]))
        selected = valid[:18]
        values = [float(o["self_cuda_ms"]) for o in selected]
        names = [str(o.get("name", "unknown")) for o in selected]
        remainder = sum(float(o["self_cuda_ms"]) for o in valid[18:])
        if remainder:
            values.append(remainder)
            names.append(f"Other ({len(valid)-18} operators)")
        total = sum(values)
        fig, axes = plt.subplots(1, 2, figsize=(15, max(5.5, .31 * len(values) + 1.8)), gridspec_kw={"width_ratios": [1.6, 1]})
        axes[0].barh(range(len(values)), values, color=[PALETTE[0]] * len(selected) + ([MUTED] if remainder else []), height=.72)
        for i, value in enumerate(values):
            axes[0].text(value + max(values) * .015, i, f"{value:.2f}  ({value/total:.1%})", va="center", fontsize=8)
        axes[0].set_yticks(range(len(values)), [textwrap.shorten(n, 63) for n in names], fontsize=8.2)
        axes[0].invert_yaxis()
        axes[0].set_xlim(0, max(values) * 1.42)
        axes[0].set_title("Self CUDA duration by operator")
        tidy_ax(axes[0], "Self CUDA kernel duration (ms; profiler capture total)")
        allvalues = np.array([float(o["self_cuda_ms"]) for o in valid])
        axes[1].plot(np.arange(1, len(valid)+1), np.cumsum(allvalues)/total, color=PALETTE[1], marker="o", ms=3)
        axes[1].axhline(.8, color=MUTED, ls="--", linewidth=1)
        axes[1].set_xlabel("Operator rank by self CUDA duration")
        axes[1].set_ylabel("Cumulative share of listed self CUDA duration")
        axes[1].set_ylim(0, 1.04)
        axes[1].yaxis.set_major_formatter(PercentFormatter(1))
        axes[1].xaxis.set_major_locator(MaxNLocator(integer=True))
        axes[1].set_title("Kernel-work concentration")
        axes[1].grid(alpha=.6)
        fig.suptitle(f"{m['model']['label']} · torch.profiler operator view", fontsize=15, fontweight="bold")
        fig.tight_layout()
        self.save(fig, f"{m['model']['id']}_operator_pareto", "Operator kernel 비용과 Pareto",
            "torch.profiler의 self CUDA kernel duration을 사용하며 같은 operator 이름의 서로 다른 input shape 기록은 합쳤습니다. 포착된 전체 profiler 실행의 합계이며 기준 inference 한 번의 wall latency가 아닙니다. 누적 비율의 분모는 입력 operator 목록의 self CUDA 합입니다. kernel 간 overlap 또는 불완전한 operator 목록이 있으면 wall latency의 가산 분해가 되지 않습니다.", m["model"]["id"])

    def make_sweeps(self, m):
        groups = defaultdict(list)
        for s in m["sweeps"]:
            if samples(s.get("wall_ms", [])).size:
                groups[str(s.get("parameter", "configuration"))].append(s)
        for parameter, rows in groups.items():
            if not rows:
                continue
            try:
                rows.sort(key=lambda s: float(s.get("value", 0)))
                xx = np.array([float(s["value"]) for s in rows])
                numerical = True
            except (TypeError, ValueError, KeyError):
                xx = np.arange(len(rows))
                numerical = False
            med = np.array([np.median(samples(s["wall_ms"])) for s in rows])
            low = np.array([np.percentile(samples(s["wall_ms"]), 10) for s in rows])
            high = np.array([np.percentile(samples(s["wall_ms"]), 90) for s in rows])
            fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.8))
            axes[0].errorbar(xx, med, yerr=[med-low, high-med], fmt="o-", color=PALETTE[0], capsize=5, lw=2)
            for x, y, row in zip(xx, med, rows):
                axes[0].annotate(f"{y:.2f}\nn={len(samples(row['wall_ms']))}", (x,y), xytext=(0,10), textcoords="offset points", ha="center", fontsize=8)
            axes[0].margins(y=.25)
            axes[0].set_xlabel(parameter)
            axes[0].set_ylabel("Synchronized host wall time (ms)")
            axes[0].set_title("Latency sweep · median with p10–p90")
            throughput = 1000 / med
            axes[1].plot(xx, throughput, "s-", color=PALETTE[2])
            axes[1].set_xlabel(parameter)
            axes[1].set_ylabel("Sequential inference calls per second (one batch / call)")
            axes[1].set_title("Reciprocal median latency · not robot control Hz")
            for ax in axes:
                ax.grid(alpha=.6)
                ax.set_xticks(xx, [str(r.get("value", i)) for i, r in enumerate(rows)])
            fig.suptitle(f"{m['model']['label']} · {parameter}", fontsize=15, fontweight="bold")
            fig.tight_layout()
            self.save(fig, f"{m['model']['id']}_sweep_{parameter}", f"{parameter} sweep",
                "각 설정에서 실제 측정된 기준 wall latency의 median과 p10–p90입니다. 오류 막대는 표본 분위수 범위이며 신뢰구간이 아닙니다. 오른쪽은 1000/median(ms)로 계산한 순차 inference 호출 처리율입니다. 한 호출은 한 batch이며 batch 안의 sample 수를 곱하지 않았습니다. 로봇 제어 주파수나 action horizon을 곱한 유효 처리량을 뜻하지 않습니다. 설정 변경에 따른 행동 품질은 이 실험으로 평가하지 않았습니다.", m["model"]["id"])

    def make_overhead(self, m):
        base = samples(m["end_to_end"].get("wall_ms", []))
        prof = samples(m.get("profiling", {}).get("wall_ms", []))
        coarse = samples(m.get("coarse_profiling", {}).get("wall_ms", []))
        series = [("Baseline", base), ("Coarse method instrumentation", coarse), ("Detailed method + module instrumentation", prof)]
        series = [(label, a) for label, a in series if len(a)]
        med = [float(np.median(a)) for _, a in series]
        ypos = list(reversed(range(len(series))))
        fig, ax = plt.subplots(figsize=(11, 4.9))
        ax.barh(ypos, med, color=PALETTE[:len(series)], height=.55)
        rng = np.random.default_rng(14)
        for y, (_, a) in zip(ypos, series):
            ax.scatter(a, y+rng.uniform(-.14,.14,len(a)), color=INK, alpha=.5, s=20, zorder=3)
        for y, value in zip(ypos, med):
            ax.text(value + max(med)*.02, y, f"{value:.3f} ms", va="center")
        ax.set_yticks(ypos, [f"{label} (n={len(a)})" for label, a in series])
        ax.set_xlim(0, max(med)*1.33)
        ax.set_title(f"{m['model']['label']} · profiling perturbation\nDetailed / baseline median = {med[-1]/med[0]:.2f}×" if med[0] else f"{m['model']['label']} · profiling perturbation")
        tidy_ax(ax, "Synchronized host wall time (ms)")
        fig.tight_layout()
        self.save(fig, f"{m['model']['id']}_instrumentation_overhead", "계측에 따른 latency 변화",
            "기준 실행, coarse method 계측, detailed method+module 계측의 별도 실행 wall latency를 비교합니다. 막대는 median, 점은 원본 관측입니다. 서로 다른 반복에서 얻은 값이며 차이를 instrumentation만의 인과적 overhead로 단정하지 않습니다. torch.profiler의 별도 CUPTI capture overhead는 이 그래프에 포함되지 않습니다.", m["model"]["id"])


def flatten_metadata(value, prefix=""):
    rows = []
    if isinstance(value, dict):
        for k, v in value.items():
            if k in ("provenance", "notes"):
                continue
            name = f"{prefix}.{k}" if prefix else str(k)
            rows.extend(flatten_metadata(v, name))
    else:
        rows.append((prefix, json.dumps(value, ensure_ascii=False) if isinstance(value, list) else str(value)))
    return rows


def table(headers, rows, cls=""):
    return f'<div class="table-scroll"><table class="{esc(cls)}"><thead><tr>' + ''.join(f'<th>{esc(h)}</th>' for h in headers) + '</tr></thead><tbody>' + ''.join('<tr>' + ''.join(f'<td>{esc(v)}</td>' for v in row) + '</tr>' for row in rows) + '</tbody></table></div>'


def tree_html(node, root_total, depth=0, color_index=0):
    value = finite(node.get("inclusive_ms")) or 0
    name = str(node.get("name", "unnamed"))
    calls = node.get("calls")
    children = node.get("children", [])
    parts = get_parts(node)
    color = PALETTE[color_index % len(PALETTE)]
    share = value / root_total * 100 if root_total else 0
    width = max(.15, min(100, share)) if value else 0
    detail = f'{value:,.3f} ms · root {share:.2f}%'
    if calls is not None:
        detail += f' · {calls} calls/inference'
    residual = max(0, value - sum(finite(c.get("inclusive_ms")) or 0 for c in children))
    labels = f'<span class="node-name" title="{esc(node.get("source", ""))}">{esc(name)}</span><span class="node-metric">{esc(detail)}</span>'
    diagnostics = ''
    extra = {k:node[k] for k in ("source", "kind", "exclusive_ms", "cpu_inclusive_ms", "cpu_exclusive_ms", "inputs", "outputs") if k in node and node[k] is not None}
    if extra:
        diagnostics = '<details class="node-diagnostics"><summary>Source · shape · exclusive / host timing</summary>' + table(["항목", "기록값"], flatten_metadata(extra), "node-data") + '</details>'
    collapsed = f'<div class="collapsed-track track"><span style="width:{width:.6f}%;background:{color}"></span></div>'
    expanded = ''
    if parts is not None and value:
        segments = []
        for i, (part_name, val, child) in enumerate(parts):
            pc = PALETTE[(i if depth == 0 else color_index) % len(PALETTE)] if child else MUTED
            pct = val / root_total * 100 if root_total else 0
            segments.append(f'<span style="width:{pct:.6f}%;background:{pc}" title="{esc(part_name)}: {val:.4f} ms"><i>{esc(part_name) if pct > 14 else ""}</i></span>')
        expanded = '<div class="expanded-track track">' + ''.join(segments) + '</div>'
    else:
        expanded = f'<div class="expanded-track track"><span style="width:{width:.6f}%;background:{color}"></span></div>'
    if not children:
        return f'<div class="tree-leaf" style="--depth:{depth}"><div class="node-row">{labels}</div>{collapsed}{diagnostics}</div>'
    child_html = ''.join(tree_html(c, root_total, depth+1, i if depth == 0 else color_index) for i, c in enumerate(children))
    residual_html = ''
    if parts is None:
        residual_html = '<p class="warning small">자식 span 합이 부모보다 큽니다. 중첩 또는 계측 차이를 확인해야 하며 이 구간은 가산 분해할 수 없습니다.</p>'
    elif residual > 1e-9:
        rp = residual / root_total * 100 if root_total else 0
        residual_html = f'<div class="residual-node"><span>Parent residual</span><span>{residual:,.3f} ms · root {rp:.2f}%</span><div class="track"><span style="width:{rp:.6f}%;background:{MUTED}"></span></div></div>'
    return f'<details class="tree-node" style="--depth:{depth}" {"open" if depth < 1 else ""}><summary><span class="node-row">{labels}</span>{collapsed}{expanded}</summary><div class="tree-children">{diagnostics}{child_html}{residual_html}</div></details>'


def figures_html(figures, mid):
    return ''.join(f'<figure id="fig-{f["key"]}"><figcaption><h3>{esc(f["title"])}</h3><p>{esc(f["caption"])}</p></figcaption><div class="figure-svg">{f["svg"]}</div><details class="export-info"><summary>원본 plot 파일 위치</summary><p>{esc(" · ".join(f["files"].values()))}</p><p class="small">이 보고서에는 그림 자체가 포함되어 있습니다. 위 경로는 workspace에서 PNG·SVG·PDF를 찾기 위한 기록이며 탐색에 필요하지 않습니다.</p></details></figure>' for f in figures if f["model_id"] == mid)


def source_links(m):
    refs = m.get("metadata", {}).get("provenance", []) + m.get("provenance", [])
    evidence_refs = m.get("configuration_evidence", {}).get("architecture", {}).get("sources", [])
    if isinstance(evidence_refs, dict):
        evidence_refs = [{"label":key,"url":url} for key,url in evidence_refs.items()]
    refs = list(refs) + list(evidence_refs)
    if not refs:
        return ''
    items = []
    for ref in refs:
        if isinstance(ref, str):
            items.append(f'<li>{esc(ref)}</li>')
        elif isinstance(ref, dict):
            url = str(ref.get("url", ""))
            label = str(ref.get("label", ref.get("title", url)))
            if url.startswith(("https://", "http://")):
                items.append(f'<li><a href="{esc(url)}" rel="noreferrer">{esc(label)}</a></li>')
            else:
                items.append(f'<li>{esc(label)} {esc(url)}</li>')
    return '<h3>구현·checkpoint 근거</h3><ul>' + ''.join(items) + '</ul>'


def stats_table(models):
    rows = []
    for m in models:
        for metric, label in [("wall_ms", "Baseline host wall"), ("device_ms", "Baseline CUDA-stream span")]:
            s = m["_stats"][metric]
            if s:
                ci = s.get("median_ci95")
                rows.append([m["model"]["label"], label, s["n"], fmt(s["mean"]), fmt(s["median"]), fmt(s["p95"]), fmt(s["std"]), f'{ci[0]:.2f}–{ci[1]:.2f}' if ci else "n<10: 미제시"])
    return table(["Model", "측정량", "n", "Mean ms", "Median ms", "Empirical p95 ms", "SD ms", "Median 95% bootstrap CI ms"], rows) if rows else '<p class="pending">아직 기준 latency 관측이 없습니다. 측정이 완료되기 전까지 비교 숫자나 그래프를 만들지 않습니다.</p>'


def workload_table(models):
    fields = [
        ("Checkpoint", lambda m: m["model"].get("checkpoint", "기록 없음")),
        ("Precision", lambda m: m["metadata"].get("precision", m["metadata"].get("dtype", m["metadata"].get("parameter_elements_by_dtype", "기록 없음")))),
        ("Attention", lambda m: m["metadata"].get("attention", "기록 없음")),
        ("Batch size", lambda m: m["metadata"].get("batch_size", m["metadata"].get("case", {}).get("batch_size", "기록 없음"))),
        ("Denoising steps", lambda m: m["metadata"].get("denoise_steps", m["metadata"].get("case", {}).get("steps", "기록 없음"))),
        ("Camera / image workload", lambda m: {k:v for k,v in m["metadata"].get("case", {}).items() if any(x in k for x in ("camera", "image", "resolution", "history"))}),
        ("Action workload", lambda m: {k:v for k,v in m["metadata"].get("case", {}).items() if "action" in k}),
        ("Tokens", lambda m: {k:v for k,v in m["metadata"].get("case", {}).items() if "token" in k}),
    ]
    rows = []
    for name, getter in fields:
        vals = [getter(m) for m in models]
        vals = [json.dumps(v, ensure_ascii=False) if isinstance(v, (dict,list)) else str(v) for v in vals]
        rows.append([name] + vals)
    return '<div class="metadata">' + table(["실험 조건"]+[m["model"]["label"] for m in models], rows) + '</div>'


def model_html(m, figures):
    mid, label = m["model"]["id"], m["model"]["label"]
    status = m["status"]
    measured = bool(m["_stats"]["wall_ms"])
    badges = f'<span class="badge {"good" if status == "measured" else "waiting"}">{esc(status)}</span>'
    content = f'<section class="panel model-panel" id="model-{slug(mid)}" data-view="{slug(mid)}"><div class="section-title"><h2>{esc(label)}</h2>{badges}</div>'
    if not measured:
        content += '<div class="pending"><strong>이 모델의 기준 latency 측정이 아직 없습니다.</strong> 아래에 표시되는 준비 상태·구현 정보는 실측 성능 결과를 대신하지 않습니다.</div>'
    elif status != "measured":
        content += f'<div class="pending"><strong>기준 latency 관측은 있으나 전체 profiling은 미완료입니다: {esc(status)}.</strong> 아직 수행되지 않았거나 실패한 하위 단계·trace·sweep은 완료된 결과로 해석할 수 없습니다.</div>'
    notes = m.get("limitations", []) + m.get("metadata", {}).get("notes", []) + m["_warnings"]
    if m.get("reason"):
        notes.insert(0, m["reason"])
    if m.get("error"):
        error = m["error"]
        notes.insert(0, f"실행 오류: {error.get('type', '')}: {error.get('message', '')}" if isinstance(error, dict) else str(error))
    if notes:
        content += '<div class="callout"><h3>해석 범위와 주의점</h3><ul>' + ''.join(f'<li>{esc(n)}</li>' for n in notes) + '</ul></div>'
    findings=[]
    wall_stats=m["_stats"]["wall_ms"]
    if wall_stats:
        s=wall_stats
        findings.append(f"기준 host wall median은 {s['median']:.3f} ms, p95는 {s['p95']:.3f} ms입니다 (n={s['n']}, 표본 SD {s['std']:.3f} ms).")
    if m.get("coarse_hierarchy",{}).get("children"):
        root=m["coarse_hierarchy"]
        largest=max(root["children"],key=lambda n:finite(n.get("inclusive_ms")) or 0)
        total=finite(root.get("inclusive_ms")) or 0
        value=finite(largest.get("inclusive_ms")) or 0
        if total:
            findings.append(f"Coarse 계층의 가장 큰 직접 자식은 {largest.get('name')} ({value:.3f} ms, 해당 계측 root의 {value/total:.1%})입니다. 이 비율의 분모는 기준 wall latency가 아닙니다.")
    repeated=summary(m.get("end_to_end_repeat",{}).get("wall_ms",[]))
    if repeated and wall_stats and wall_stats["median"]:
        change=(repeated["median"]/wall_stats["median"]-1)*100
        findings.append(f"Sweep 후 baseline 재측정 median은 {repeated['median']:.3f} ms로 최초 대비 {change:+.2f}%입니다. 차이의 원인은 이 결과만으로 단정하지 않습니다.")
    nfe=[r for r in m.get("sweeps",[]) if r.get("parameter")=="denoise_steps" and samples(r.get("wall_ms",[])).size]
    if len(nfe)>1:
        nfe.sort(key=lambda r:float(r["value"]))
        first,last=nfe[0],nfe[-1]
        findings.append(f"동일 모델의 NFE sweep에서 steps={first['value']} median {np.median(samples(first['wall_ms'])):.3f} ms, steps={last['value']} median {np.median(samples(last['wall_ms'])):.3f} ms가 관측되었습니다. 행동 품질은 평가하지 않았습니다.")
    if findings:
        content += '<div class="callout"><h3>측정값에서 직접 확인되는 결과</h3><ul>' + ''.join(f'<li>{esc(n)}</li>' for n in findings) + '</ul></div>'
    content += stats_table([m])
    for hierarchy_key, hierarchy_title in [("coarse_hierarchy", "Coarse method 계층"), ("hierarchy", "Detailed method + module 계층")]:
        if not m.get(hierarchy_key):
            continue
        root = m[hierarchy_key]
        total = finite(root.get("inclusive_ms")) or 0
        content += f'<section class="hierarchy-section"><h3>{esc(hierarchy_title)} · 확장 가능한 latency 계층</h3><p>화살표를 눌러 부모 막대를 직접 자식 기여도와 회색 residual로 분할하세요. 이 계층 안의 모든 막대 폭은 같은 root 평균을 기준으로 합니다. 이 시각화는 JavaScript 없이도 작동합니다.</p><div class="legend"><span><i style="background:#0072B2"></i>Instrumented stream span</span><span><i style="background:#8A9AA7"></i>Parent residual</span></div>'
        content += f'<p class="metric-note">Root {total:.3f} ms · {esc(hierarchy_title)} 실행 평균 · launch gap 포함 · baseline과 다른 계층 pass의 분모와 별도</p>'
        content += tree_html(root, total) + '</section>'
    content += figures_html(figures, mid)
    metadata = {"model": m["model"], **m.get("metadata", {})}
    content += '<details class="metadata" open><summary>실험 설정과 재현 정보</summary>' + table(["항목", "기록값"], flatten_metadata(metadata)) + f'<p class="small">원본 측정 파일: {esc(m["source_file"])}</p></details>'
    content += source_links(m)
    if m.get("configuration_evidence"):
        ev=m["configuration_evidence"]
        content += '<details class="metadata"><summary>소스 기반 구조·CPU 검증 기록 (GPU latency 아님)</summary>'
        content += table(["Evidence file", "Path"], [(k,v) for k,v in ev.items() if k.endswith("_source_file")])
        arch=ev.get("architecture",{})
        for key in ("workload","parameters","primary_workload","dit_block_schedule","scope","excluded","deviations","pitfalls","interpretation","important_default_mismatches"):
            if key in arch:
                content += f'<h3>{esc(key)}</h3>' + table(["항목","검증된 기록"], flatten_metadata(arch[key],key))
        content += '</details>'
    if m.get("profiling", {}).get("notes"):
        content += '<h3>Profiling 기록</h3><ul>' + ''.join(f'<li>{esc(n)}</li>' for n in m["profiling"]["notes"]) + '</ul>'
    content += '</section>'
    return content


CSS = """
:root{--ink:#153047;--muted:#5d7080;--line:#dce5ed;--bg:#eef3f8;--accent:#0072b2;--card:#fff;color-scheme:light;font-family:Inter,'Noto Sans KR','Apple SD Gothic Neo',system-ui,sans-serif}*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);line-height:1.65}a{color:#006ba7}a:focus-visible,summary:focus-visible,button:focus-visible{outline:3px solid #e69f00;outline-offset:4px}header{background:#102c42;color:white;padding:48px max(24px,calc((100vw - 1420px)/2));border-bottom:6px solid #56b4e9}header .eyebrow{font-size:12px;letter-spacing:.18em;text-transform:uppercase;color:#a9dbf4;font-weight:700}h1{font-size:clamp(28px,4vw,45px);line-height:1.2;letter-spacing:-.04em;margin:14px 0}header p{color:#d3e1ed;max-width:1000px;margin:14px 0}.stamp{font-size:12px;opacity:.85}main{max-width:1480px;margin:0 auto;padding:24px}.sticky-nav{position:sticky;top:0;z-index:8;background:#eef3f8f2;backdrop-filter:blur(12px);padding:12px 0;display:flex;gap:8px;flex-wrap:wrap;border-bottom:1px solid var(--line);margin-bottom:24px}.nav-link{display:inline-flex;align-items:center;min-height:44px;text-decoration:none;padding:9px 17px;border:1px solid #b9cbd9;border-radius:8px;background:#fff;color:var(--ink);font-size:14px;font-weight:650}.nav-link[aria-current=true]{color:#fff;background:var(--accent);border-color:var(--accent)}.panel{background:var(--card);padding:30px;margin:0 0 26px;border:1px solid var(--line);border-radius:14px;box-shadow:0 3px 10px #18344b04;scroll-margin-top:95px}.section-title{display:flex;align-items:center;gap:16px;flex-wrap:wrap}h2{font-size:27px;line-height:1.3;margin:0 0 17px;letter-spacing:-.03em}h3{font-size:18px;line-height:1.4;margin:22px 0 10px}p{margin:10px 0 16px}.small{font-size:12px;color:var(--muted)}.badge{font-size:12px;font-weight:750;border-radius:25px;padding:4px 12px;margin-bottom:15px}.good{background:#dcf5e9;color:#146549}.waiting{background:#fff1d4;color:#865500}.pending,.warning{background:#fff6e5;border-left:4px solid #e69f00;padding:15px 20px;border-radius:5px}.callout{background:#f2f7fb;border-left:4px solid #0072b2;padding:12px 22px;margin:18px 0;border-radius:6px}.callout h3{margin-top:3px}.tier-grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:14px;margin:22px 0}.tier{padding:17px;background:#f4f8fb;border-radius:8px;border-top:3px solid #0072b2}.tier:nth-child(2){border-color:#d55e00}.tier:nth-child(3){border-color:#009e73}.tier strong{display:block;font-size:15px}.tier p{font-size:13px;margin:8px 0 0}.table-scroll{overflow-x:auto;margin:18px 0}table{border-collapse:collapse;width:100%;font-size:12px;font-variant-numeric:tabular-nums}th,td{text-align:left;border-bottom:1px solid var(--line);padding:11px 12px;vertical-align:top;white-space:nowrap}th{background:#edf4f9;color:#3f576a;font-size:11px}tr:nth-child(even) td{background:#fafcfe}.metadata td{white-space:normal;word-break:break-word}.metadata td:first-child{width:30%;font-weight:600}.metadata{margin-top:28px}.metadata>summary,.export-info>summary{padding:10px 0;font-weight:650;cursor:pointer}.export-info{font-size:12px;color:var(--muted);margin:4px 20px}.export-info p{overflow-wrap:anywhere}.hierarchy-section{margin:30px 0;background:#f8fafc;border:1px solid #dbe5ee;border-radius:10px;padding:22px}.metric-note{font-size:12px;font-weight:600;color:#775139}.legend{display:flex;gap:20px;flex-wrap:wrap;font-size:12px}.legend span{display:inline-flex;align-items:center;gap:7px}.legend i{display:inline-block;width:12px;height:12px;border-radius:2px}.tree-node,.tree-leaf{margin:8px 0;border-top:1px solid #e2eaf1;padding-top:7px}.tree-node>summary{cursor:pointer;padding:5px 3px 9px;list-style:none}.tree-node>summary::-webkit-details-marker{display:none}.tree-node>summary:before{content:'▸';float:left;margin-right:8px;color:#526b7e}.tree-node[open]>summary:before{content:'▾'}.node-row{display:flex;align-items:baseline;justify-content:space-between;gap:12px;font-size:12px;line-height:1.5}.node-name{font-weight:650;overflow-wrap:anywhere;max-width:70%}.node-metric{white-space:nowrap;font-variant-numeric:tabular-nums;font-size:11px;color:#4c6375}.track{height:23px;display:flex;background:#e6edf3;border-radius:3px;margin-top:7px;overflow:hidden}.track>span{height:100%;display:block;flex-shrink:0;min-width:0;position:relative;border-right:1px solid #ffffff8a}.track i{font-style:normal;color:white;font-size:9px;line-height:23px;white-space:nowrap;padding-left:6px;overflow:hidden;display:block}.tree-node>summary>.expanded-track{display:none}.tree-node[open]>summary>.collapsed-track{display:none}.tree-node[open]>summary>.expanded-track{display:flex}.tree-children{padding-left:16px;border-left:2px solid #ccdbe6;margin-left:5px}.tree-leaf{padding:6px 3px}.tree-leaf .track{height:16px}.residual-node{font-size:11px;color:#697f90;margin:8px 3px;display:flex;justify-content:space-between;flex-wrap:wrap}.residual-node .track{width:100%;height:12px}.figure-svg{overflow-x:auto;padding:10px}.figure-svg>svg{display:block;width:100%;height:auto;min-width:650px}figure{margin:28px 0;border:1px solid var(--line);border-radius:10px;overflow:hidden;background:white}figcaption{padding:18px 22px;background:#f6f9fc;border-bottom:1px solid #e3ebf2}figcaption h3{margin:0 0 8px}figcaption p{font-size:12px;color:#52697b;max-width:1180px;margin:0}.summary-cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:16px;margin:20px 0}.summary-card{padding:20px;border:1px solid var(--line);border-radius:9px}.summary-card .value{font-size:32px;font-weight:750;line-height:1.4;font-variant-numeric:tabular-nums}.summary-card .label{font-size:13px;color:var(--muted)}.summary-card .model{font-weight:700}.summary-card .unit{font-size:16px;font-weight:500}.js-only{display:none}.js-enabled .js-only{display:initial}button{font:inherit;color:var(--ink);cursor:pointer;border:1px solid #a9bfce;background:white;border-radius:5px;padding:7px 13px}.toolbar{display:flex;gap:10px;margin:15px 0}.footer{font-size:12px;color:var(--muted);padding:5px 20px 30px}code{font-size:.92em;background:#edf3f8;padding:2px 5px;border-radius:3px}.status-line{font-size:13px;color:#d6e7f3}.panel[hidden]{display:none!important}@media(max-width:780px){main{padding:12px}.panel{padding:20px 15px}.tier-grid{grid-template-columns:1fr}.sticky-nav{gap:5px}.nav-link{font-size:12px;padding:8px 10px}.node-row{display:block}.node-name{max-width:100%}.node-metric{display:block}.tree-children{padding-left:9px}.hierarchy-section{padding:12px}.figure-svg>svg{min-width:600px}}@media print{body{background:#fff}.sticky-nav,.js-only{display:none!important}.panel{box-shadow:none;border:0;padding:15px 0}.panel[hidden]{display:block!important}figure{break-inside:avoid}.figure-svg>svg{min-width:0}header{padding:20px;color:#153047;background:#fff}header p,.stamp,.status-line,header .eyebrow{color:#52697b}.export-info{display:none}.tree-node:not([open])>.tree-children{display:block}}
"""

CSS += """
/* All hierarchy tracks share a common pixel origin and root denominator.
   Indent only labels, never the track container: deep nesting must not shrink
   the apparent contribution of the same measured duration. */
.tree-children{padding-left:0;border-left:0;margin-left:0}
.tree-node>summary:before{margin-left:calc(var(--depth)*14px)}
.tree-leaf>.node-row{padding-left:calc(var(--depth)*14px)}
.node-diagnostics{font-size:11px;color:var(--muted);margin:3px 3px 10px calc(var(--depth)*14px + 3px)}
.node-diagnostics>summary{cursor:pointer;font-weight:500;padding:3px 0}
.node-diagnostics td{white-space:normal;word-break:break-word}
.node-diagnostics td:first-child{min-width:130px}
.metadata table{table-layout:fixed}
.metadata th,.metadata td{white-space:normal;overflow-wrap:anywhere}
@media(max-width:780px){.tree-children{padding-left:0}.tree-node>summary:before{margin-left:calc(var(--depth)*7px)}.tree-leaf>.node-row{padding-left:calc(var(--depth)*7px)}}
"""


JS = """
(()=>{'use strict';
document.documentElement.classList.add('js-enabled');
const links=[...document.querySelectorAll('.nav-link')];
const panels=[...document.querySelectorAll('main > .panel')];
function show(target){
  if(target==='all'){panels.forEach(p=>p.hidden=false);}else{panels.forEach(p=>p.hidden=p.dataset.view!==target);}
  links.forEach(a=>a.setAttribute('aria-current',String(a.dataset.target===target)));
}
links.forEach(a=>a.addEventListener('click',e=>{e.preventDefault();show(a.dataset.target);window.scrollTo({top:document.querySelector('main').offsetTop,behavior:'smooth'});}));
document.getElementById('expand-all').addEventListener('click',()=>document.querySelectorAll('.tree-node').forEach(d=>d.open=true));
document.getElementById('collapse-all').addEventListener('click',()=>document.querySelectorAll('.tree-node').forEach(d=>d.open=false));
document.getElementById('download-data').addEventListener('click',()=>{
 const raw=document.getElementById('measurement-data').textContent;
 const blob=new Blob([raw],{type:'application/json'});const url=URL.createObjectURL(blob);
 const a=document.createElement('a');a.href=url;a.download='vla_latency_measurements.json';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
});
const hash=location.hash.replace('#','');
const match=panels.find(p=>p.id===hash);
show(match?match.dataset.view:'overview');
})();
"""


def build_html(models, renderer, title):
    measured = [m for m in models if m["_stats"]["wall_ms"]]
    completed = [m for m in models if m["status"] == "measured"]
    created = datetime.now(timezone(timedelta(hours=9))).strftime("%Y-%m-%d %H:%M KST")
    nav = '<a class="nav-link" href="#overview" data-target="overview">전체 비교</a>'
    nav += ''.join(f'<a class="nav-link" href="#model-{slug(m["model"]["id"])}" data-target="{slug(m["model"]["id"])}">{esc(m["model"]["label"])}</a>' for m in models)
    nav += '<a class="nav-link" href="#methods" data-target="methods">측정 방법·해석</a><a class="nav-link" href="#overview" data-target="all">모든 결과</a>'
    cards = ''
    for m in models:
        s = m["_stats"]["wall_ms"]
        val = f'{s["median"]:.2f} <span class="unit">ms</span>' if s else '측정 대기'
        tail = f'p95 {s["p95"]:.2f} ms · n={s["n"]}' if s else str(m.get("reason", m["status"]))
        cards += f'<div class="summary-card"><div class="model">{esc(m["model"]["label"])}</div><div class="value">{val}</div><div class="label">Baseline wall median</div><p class="small">{esc(tail)}</p></div>'
    intro = '<section class="panel" id="overview" data-view="overview"><h2>실측 결과 개요</h2>'
    if len(measured) != len(models) or len(completed) != len(models):
        intro += f'<div class="pending"><strong>진행 중: {len(models)}개 모델 중 {len(measured)}개에 기준 latency 관측이 있으며 전체 profiling 완료 모델은 {len(completed)}개입니다.</strong> 다른 사용자의 GPU 작업이 끝나기 전에는 GPU를 사용하지 않습니다. 측정 대기·차단 상태의 모델에 성능 수치를 대입하지 않습니다.</div>'
    intro += '<div class="summary-cards">' + cards + '</div>'
    intro += '<div class="tier-grid"><div class="tier"><strong>1 · Baseline end-to-end</strong><p>동기화된 host wall latency와 CUDA-stream span. 사용자 체감 inference 비용을 평가하는 기준입니다.</p></div><div class="tier"><strong>2 · Hierarchical instrumentation</strong><p>별도 계층 계측 실행의 inclusive span과 parent residual. CUDA launch gap과 계측 영향이 포함됩니다.</p></div><div class="tier"><strong>3 · Operator kernel work</strong><p>별도 torch.profiler의 self CUDA duration. 실제 kernel 비용의 집계이며 wall 또는 event span과 직접 합산하지 않습니다.</p></div></div>'
    intro += '<div class="callout"><strong>Native workload 비교입니다.</strong> 입력 이미지 수·토큰 수·action horizon·정밀도·attention backend·NFE가 다를 수 있습니다. 여기서 관측된 모델 간 latency 차이를 동일 조건의 아키텍처 speedup으로 해석하면 안 됩니다.</div>'
    intro += workload_table(models) + stats_table(models) + figures_html(renderer.figures, "overview") + '</section>'
    methods = '''<section class="panel" id="methods" data-view="methods"><h2>측정 방법과 정확한 읽는 법</h2>
<h3>서로 다른 세 가지 시간을 분리합니다</h3><p><strong>Host wall time</strong>은 기록된 측정 경계에서 host timer로 측정한 경과시간입니다. CUDA 작업 완료를 동기화한 기준 실험만 비교 대상으로 사용합니다. 전처리·tokenization·device transfer·후처리의 포함 여부는 각 모델의 실험 메타데이터를 확인해야 합니다.</p><p><strong>CUDA-stream span</strong>은 CUDA event 사이의 stream 경과시간입니다. kernel이 실제 실행되는 시간뿐 아니라 host가 다음 kernel을 launch할 때까지의 빈 구간도 포함할 수 있습니다. <strong>Self CUDA kernel duration</strong>은 torch.profiler가 operator에 귀속한 kernel duration입니다. 이 세 측정량의 차이를 곧바로 CPU overhead라고 단정하지 않습니다.</p>
<h3>계층 합산 규칙</h3><p>Inclusive span은 자식 실행을 포함합니다. Exclusive/residual은 부모 inclusive에서 직접 자식 inclusive 합을 뺀 구간입니다. 동일 깊이의 겹치지 않는 형제와 부모 residual만 더할 수 있습니다. 부모와 자식을 함께 더하면 중복 계산입니다. 자식 합이 부모를 유의하게 초과하는 경우 경고를 표시하고 가산 분해 그림에서 제외합니다. Stream concurrency가 있다면 event span도 단순 가산이 성립하지 않을 수 있습니다.</p>
<h3>표본과 통계</h3><p>표에는 유효한 원본 관측 수 n, 평균, 중앙값, 경험적 p95, 표본 표준편차를 표시합니다. 분위수는 선형 보간이며 p95도 작은 표본에서 불안정합니다. 표본 50개의 p99는 사실상 최상단 몇 관측에 의존하므로 주요 표에서 제외했습니다. n≥10에서만 2,000회 비모수 bootstrap으로 median의 95% percentile 구간을 제공합니다. 이 구간은 독립·동일 분포 표본 가정에 의존하고 GPU 온도·clock·반복 간 상관을 보정하지 않습니다. 실측 이상치를 임의로 제거하지 않습니다.</p>
<h3>비교 범위와 재현성</h3><p>모델 checkpoint, 소스 revision, precision, attention backend, image 크기·개수, text 길이, action horizon, batch size, denoising steps, warmup과 repetition 수가 모두 속도에 영향을 줍니다. 각 모델 기본값을 사용한 결과와 동일 설정으로 통제한 비교를 구분해야 합니다. 이 보고서는 기록된 workload의 latency 분석이며 로봇 task 성공률이나 행동 품질 평가가 아닙니다.</p><p>보고서의 그림은 실제 입력 JSON에 있는 관측만 사용합니다. 기본 화면·모델 선택·계층 막대·모든 그림은 이 HTML 한 파일에 포함되어 있으며 서버와 네트워크 없이 볼 수 있습니다. JavaScript가 차단되어도 모든 결과가 표시되고 native 펼치기/접기가 작동합니다.</p>
<h3>원본 관측</h3><p>측정 JSON 전체를 이 파일에 포함했습니다. 아래 버튼은 네트워크 없이 JSON을 다운로드합니다. 원본 파일과 SVG·PDF·PNG는 workspace에 별도로 보존됩니다.</p><button id="download-data" class="js-only" type="button">포함된 측정 JSON 저장</button>
</section>'''
    clean_data = [{k: v for k,v in m.items() if not k.startswith("_")} for m in models]
    embedded = json.dumps(clean_data, ensure_ascii=False).replace("<", "\\u003c").replace("&", "\\u0026")
    return f'<!doctype html><html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><meta name="color-scheme" content="light"><title>{esc(title)}</title><style>{CSS}</style></head><body><header><div class="eyebrow">VLA inference · reproducible latency analysis</div><h1>{esc(title)}</h1><p>π₀.₅와 GR00T N1.7의 기준 latency, 계층별 실행 구간, denoising 반복, layer 및 operator 비용을 서로 다른 측정 수준으로 분리하여 분석합니다.</p><div class="status-line">기준 관측 {len(measured)}/{len(models)} · 전체 profiling 완료 {len(completed)}/{len(models)} · 생성 {created} · 단일 파일 / 오프라인 지원</div></header><main><nav class="sticky-nav" aria-label="보고서 선택">{nav}</nav><div class="toolbar js-only"><button id="expand-all" type="button">계층 모두 펼치기</button><button id="collapse-all" type="button">계층 모두 접기</button></div>{intro}{"".join(model_html(m, renderer.figures) for m in models)}{methods}<footer class="footer">Generated from preserved measurement JSON. Each plotted value must be traced to an actual observation. 보고서 생성 자체는 GPU를 사용하지 않습니다.</footer></main><script id="measurement-data" type="application/json">{embedded}</script><script>{JS}</script></body></html>'


def export_csv(models, directory):
    with (directory / "latency_samples.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["model", "tier", "metric", "index", "milliseconds"])
        for m in models:
            for tier, obj in [("baseline", m.get("end_to_end", {})), ("instrumented", m.get("profiling", {}))]:
                for metric in ("wall_ms", "device_ms"):
                    for i, value in enumerate(obj.get(metric, [])):
                        writer.writerow([m["model"]["id"], tier, metric, i, value])
    with (directory / "hierarchy.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["model", "path", "depth", "inclusive_ms", "exclusive_ms_recorded", "residual_ms_computed", "calls_per_inference", "additive_partition_valid"])
        def walk(mid, n, path="", depth=0):
            name = str(n.get("name", "unknown"))
            route = f"{path}/{name}" if path else name
            val = finite(n.get("inclusive_ms"))
            childsum = sum(finite(c.get("inclusive_ms")) or 0 for c in n.get("children", []))
            writer.writerow([mid, route, depth, val, n.get("exclusive_ms", ""), val-childsum if val is not None else "", n.get("calls", ""), get_parts(n) is not None])
            for c in n.get("children", []):
                walk(mid, c, route, depth+1)
        for m in models:
            if m.get("hierarchy"):
                walk(m["model"]["id"], m["hierarchy"])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", type=Path, default=ROOT/"results", help="Directory of schema_version=1 per-model JSON files")
    ap.add_argument("--output", type=Path, default=ROOT/"reports"/"index.html")
    ap.add_argument("--plots", type=Path, default=ROOT/"plots")
    ap.add_argument("--title", default="VLA 계층적 Latency Profiling")
    ap.add_argument("--inputs", nargs="*", type=Path, help="Explicit per-model JSON files instead of directory scan")
    args = ap.parse_args()
    paths = args.inputs if args.inputs else [p for p in sorted(args.results.glob("*.json")) if not p.stem.endswith("_smoke")]
    models = []
    for path in paths:
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError) as e:
            print(f"SKIP {path.name}: {e}")
            continue
        if not isinstance(raw, dict) or "model" not in raw:
            continue
        models.append(normalize_result(raw, path))
    if not models:
        raise SystemExit("No per-model measurement/status JSON found. No report or placeholder measurements generated.")
    models.sort(key=lambda m:({"pi05":0,"groot_n17":1}.get(m["model"]["id"],2),m["model"]["id"]))
    renderer = Renderer(args.output, args.plots)
    renderer.make_comparison(models)
    renderer.make_static_comparison(models)
    for m in models:
        renderer.make_model(m)
    args.output.write_text(build_html(models, renderer, args.title), encoding="utf-8")
    export_csv(models, args.output.parent)
    manifest = {"report": str(args.output), "model_count": len(models), "measured_model_count": sum(bool(m["_stats"]["wall_ms"]) for m in models), "completed_model_count": sum(m["status"] == "measured" for m in models), "figures": renderer.exports,
                "statistics": {m["model"]["id"]:m["_stats"] for m in models}, "warnings": {m["model"]["id"]:m["_warnings"] for m in models}}
    (args.output.parent/"report_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"report":str(args.output), "figures":len(renderer.figures), "measured_models":manifest["measured_model_count"], "warnings":manifest["warnings"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
