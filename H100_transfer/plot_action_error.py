"""Make paired held-out normalized action-error figures from recorded evaluations."""
import json
from pathlib import Path

from matplotlib.ticker import NullLocator
import numpy as np


ROOT = Path(__file__).resolve().parent
LIBERO = ROOT / "groot/n16/results/calibration"
KITCHEN = ROOT / "groot16-robocasa/results"
XIAOMI = ROOT / "xiaomi/maps"
PAIR_KEYS = ("groot-libero", "groot-kitchen", "xiaomi-kitchen")


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _libero_pairs():
    samples = {}
    for path in sorted((LIBERO / "offline/test").glob("*.json")):
        batch = _read(path)
        ids = batch["paths"]
        dense10 = batch["mse"]
        dense4 = batch["mse_vs_native"]
        if batch["native_steps"] != 4:
            raise ValueError(f"Unexpected native reference in {path}")
        columns = (dense10["S6"], dense10["M_40"], dense4["S2"], dense4["N4_native_M_40"])
        for name, *errors in zip(ids, *columns, strict=True):
            if name in samples:
                raise ValueError(f"Duplicate LIBERO test observation {name}")
            samples[name] = errors
    expected = _read(LIBERO / "split.json")["test"]
    if set(samples) != set(expected) or len(samples) != 140:
        raise ValueError("Incomplete 140-call LIBERO test split")
    return np.array([samples[k] for k in sorted(samples)])


def _kitchen_pairs():
    rows = _read(KITCHEN / "heldout.json")
    values = {(r["task"], r["condition"]): r for r in rows}
    if len(values) != len(rows):
        raise ValueError("Duplicate GR00T Kitchen task and condition")
    tasks = sorted(_read(ROOT / "robocasa24.json")["task_horizons_Xiaomi"])
    if len(tasks) != 24 or set(tasks) != {task for task, _ in values}:
        raise ValueError("Expected the 24 held-out RoboCasa Kitchen tasks")
    return np.array([
        [values[task, "S6"]["mse_vs_10"], values[task, "M_40"]["mse_vs_10"],
         values[task, "S2"]["mse_vs_native4"], values[task, "N4_native_M_40"]["mse_vs_native4"]]
        for task in tasks
    ])


def _xiaomi_pairs():
    cases = _read(XIAOMI / "heldout_replay.json")["cases"]
    if len(cases) != 5 or len({case["file"] for case in cases}) != 5:
        raise ValueError("Expected five distinct held-out XR-1 frames")
    return np.array([[r["S6"], r["M40_N10"], r["S3"], r["M40_N5"]] for r in cases])


def _value(number):
    return f"{number:.2e}".replace("e-0", "e-").replace("e+0", "e+")


def _log_ticks(values):
    """Choose enclosing, shared log limits using clean decades and at most five ticks."""
    low = int(np.floor(np.log10(values.min())))
    high = int(np.ceil(np.log10(values.max())))
    # If the range spans just one decade, 1/2/5 divisions remain readable.
    if high-low <= 1:
        return np.array([10.**low, 2.*10.**low, 5.*10.**low, 10.**(low+1)])
    stride = max(1, int(np.ceil((high-low)/4)))
    exponents = list(range(low, high, stride)) + [high]
    return 10.**np.array(exponents, dtype=float)


def _tick_label(x):
    return f"{x:.0e}".replace("e-0","e-").replace("e+00","").replace("e+0","e+")


def _scatter(ax, paired, reduced_name, ticks, style):
    style.axis(ax, grid="both")
    ax.tick_params(axis="x", pad=12)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.plot([ticks[0],ticks[-1]], [ticks[0],ticks[-1]], color=style.BLACK,
            linestyle="--", linewidth=2.0, zorder=2)
    ax.scatter(paired[:,0], paired[:,1], s=4.5**2, marker="o", facecolors=style.BLUE,
               edgecolors=style.BLACK, linewidths=0.4, zorder=3)
    labels = [_tick_label(tick) for tick in ticks]
    ax.set_xticks(ticks, labels=labels)
    ax.set_yticks(ticks, labels=labels)
    ax.xaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_minor_locator(NullLocator())
    ax.margins(0)
    ax.set_xlim(ticks[0],ticks[-1],auto=False)
    ax.set_ylim(ticks[0],ticks[-1],auto=False)
    ax.set_xlabel(f"{reduced_name} action MSE", fontweight="bold")
    ax.set_ylabel("M40 action MSE", fontweight="bold")


def _statistics(fig, frame, panel_right, paired, reduced_name):
    """Place the numeric summary beside the scatter at the common 24-point size."""
    left = frame.x1 + 0.019
    right = panel_right
    width = right-left
    columns = [left, left+0.65*width, right]
    rows = [
        ("Statistic", reduced_name, "M40"),
        ("Median", *[_value(np.median(col)) for col in paired.T]),
        ("P90", *[_value(np.percentile(col,90)) for col in paired.T]),
        ("Mean", *[_value(np.mean(col)) for col in paired.T]),
        ("Max", *[_value(np.max(col)) for col in paired.T]),
    ]
    for i,row in enumerate(rows):
        y = frame.y1 - (0.03+i*0.163)*frame.height
        for j,(label,x) in enumerate(zip(row,columns,strict=True)):
            fig.text(x,y,label,ha="left" if j==0 else "right",va="top",
                     fontweight="bold" if i==0 else "normal")
    lower = int(np.count_nonzero(paired[:,1] < paired[:,0]))
    fig.text(left,frame.y0 + 0.06*frame.height, f"M40 lower in {lower}/{len(paired)} pairs",
             ha="left",va="center")


def action_error_figure(pair_key, title):
    """Return a CoCo two-column Figure. The caller's title belongs to its external caption."""
    import coco_style as style

    loaders = {"groot-libero": _libero_pairs, "groot-kitchen": _kitchen_pairs,
               "xiaomi-kitchen": _xiaomi_pairs}
    if pair_key not in loaders:
        raise ValueError(f"pair_key must be one of {PAIR_KEYS}")
    values = loaders[pair_key]()
    if not np.isfinite(values).all() or np.any(values <= 0):
        raise ValueError("Log axes require positive finite action MSE in every recorded case")
    native = 5 if pair_key == "xiaomi-kitchen" else 4
    reductions = ("S6", "S3" if native==5 else "S2")
    sample = {
        "groot-libero": f"{len(values)} held-out calls",
        "groot-kitchen": f"{len(values)} tasks, one held-out input each",
        "xiaomi-kitchen": f"{len(values)} held-out frames",
    }[pair_key]
    fig, axes = style.layout(2,left=0.061,right=0.982,bottom=0.33,top=0.96,gap=0.079,double=True)
    ticks = _log_ticks(values)
    for j, (ax, name, nsteps) in enumerate(zip(axes,reductions,(10,native),strict=True)):
        panel = ax.get_position().frozen()
        ax.set_position([panel.x0,panel.y0,panel.width*0.485,panel.height])
        frame = ax.get_position()
        paired = values[:,2*j:2*j+2]
        _scatter(ax,paired,name,ticks,style)
        _statistics(fig,frame,panel.x1,paired,name)
        caption = (f"({'ab'[j]}) Normalized action error, {nsteps}-step reference "
                   f"({sample})")
        caption_artist = style.caption(ax, caption)
        caption_artist.set_x((panel.x0 + panel.x1) / 2)
    return fig
