"""CoCo Style Figure v1.6 layout, rendering and geometry checks."""
import json
from itertools import combinations
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fonts
import matplotlib.pyplot as plt
from matplotlib.colors import to_hex
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.text import Text
import numpy as np

BLACK, RED, YELLOW, GREEN, BLUE, WHITE = "#000000", "#FF0000", "#FFC000", "#92D050", "#0070C0", "#FFFFFF"
PALETTE = (BLACK, RED, YELLOW, GREEN, BLUE)
SINGLE, DOUBLE = (37.41, 12.42), (74.83, 13.13)
BORDER = 1.20
FONT_SIZE = 24
RECORDS = {}


def configure():
    root = Path(__file__).resolve().parent
    for file in (root / ".cache/coco-fonts").rglob("*.ttf"):
        fonts.fontManager.addfont(file)
    families = {font.name for font in fonts.fontManager.ttflist}
    actual = next(f for f in ("Calibri", "Carlito", "Liberation Sans", "DejaVu Sans") if f in families)
    plt.rcParams.update({
        "font.family": actual, "font.size": FONT_SIZE, "font.weight": "normal",
        "text.color": BLACK, "axes.labelcolor": BLACK, "axes.labelsize": FONT_SIZE,
        "axes.labelweight": "bold", "axes.linewidth": BORDER, "axes.edgecolor": BLACK,
        "axes.facecolor": WHITE, "figure.facecolor": WHITE, "savefig.facecolor": WHITE,
        "savefig.transparent": False, "xtick.color": BLACK, "ytick.color": BLACK,
        "xtick.labelsize": FONT_SIZE, "ytick.labelsize": FONT_SIZE, "axes.unicode_minus": False,
        "axes.axisbelow": True, "axes.grid": False, "lines.linewidth": 2.60, "lines.scale_dashes": False,
        "grid.color": BLACK, "grid.alpha": 1, "grid.linestyle": (0, (3.5, 3.5)), "grid.linewidth": .60,
        "hatch.linewidth": .65, "pdf.fonttype": 42, "svg.fonttype": "none",
    })
    return actual


def layout(panels=1, *, left=.085, right=.975, bottom=.25, top=.75, gap=.075,
           double=None, size_cm=None):
    if double is None:
        double = panels > 1
    cm = size_cm if size_cm is not None else (DOUBLE if double else SINGLE)
    fig = plt.figure(figsize=[v / 2.54 for v in cm], dpi=100, layout=None)
    if size_cm is not None:
        fig._coco_size_cm = tuple(size_cm)
    width = (right-left-gap*(panels-1))/panels
    if width <= 0:
        raise ValueError("Panel layout leaves no plot area")
    axes = tuple(fig.add_axes((left+i*(width+gap), bottom, width, top-bottom)) for i in range(panels))
    return fig, axes


def axis(ax, grid="y"):
    for spine in ax.spines.values():
        spine.set(visible=True, color=BLACK, linewidth=BORDER, linestyle="-", zorder=6)
    ax.set_axisbelow(True)
    ax.minorticks_off()
    ax.tick_params(which="major", length=4, width=.8, pad=5)
    if grid is not None:
        ax.grid(True, axis=grid, which="major")
    return ax


def ticks(ax, values, which="y"):
    values = tuple(values)
    getattr(ax, f"set_{which}ticks")(values)
    ax.margins(**{which: 0})
    getattr(ax, f"set_{which}lim")(values[0], values[-1], auto=False)
    ax.minorticks_off()


def nice_ticks(low, high, *, zero=False, integer=False):
    """Select clean, equally spaced limits including all requested values."""
    if zero:
        low, high = min(low, 0), max(high, 0)
    if high <= low:
        high = low + 1
    scale = math.floor(math.log10((high-low)/4))
    candidates = []
    for power in range(scale-1, scale+3):
        for mantissa in (1, 2, 2.5, 5):
            step = mantissa * 10**power
            if integer and step != int(step):
                continue
            lo = math.floor(low/step+1e-10)
            hi = math.ceil(high/step-1e-10)
            n = hi-lo+1
            if 3 <= n <= 5:
                candidates.append((abs(n-5), (hi-lo)*step, step, lo, hi))
    _, _, step, lo, hi = min(candidates)
    return [round(i*step, 12) for i in range(lo, hi+1)]


def caption(ax, text, *, y=.025):
    box = ax.get_position()
    return ax.figure.text((box.x0+box.x1)/2, y, text, ha="center", va="bottom", weight="bold")


def reference(ax, value, which="y"):
    limits = ax.get_ylim() if which == "y" else ax.get_xlim()
    if any(np.isclose(value, bound) for bound in limits):
        return
    draw = ax.axhline if which == "y" else ax.axvline
    draw(value, color=BLACK, linewidth=2.00, linestyle=(0, (5, 4)), zorder=2)


def legend(fig, axes, items):
    """Items are (label, color[, hatch[, marker]]), with patch or marker glyphs."""
    if len(items) <= 1:
        return
    renderer = fig.canvas.get_renderer()
    px = fig.dpi/72
    span = [ax.get_window_extent(renderer) for ax in axes]
    left, right = min(b.x0 for b in span), max(b.x1 for b in span)
    bottom = max(b.y1 for b in span) + .18*fig.dpi
    inverse = fig.transFigure.inverted()
    glyph, gap = 13*px, 4*px
    inset = BORDER*px/2
    entries = []
    for item in items:
        label, color, *extra = item
        hatch, marker = (extra + [None, None])[:2]
        text = fig.text(0, 0, label, va="center", ha="left")
        width = text.get_window_extent(renderer).width + glyph + gap
        entries.append((text, color, hatch, marker, width))

    def clearance(row):
        return (right-left-2*inset-sum(entry[4] for entry in row))/(len(row)+1)

    rows = [entries]
    if clearance(entries) < 6*px:
        options = [(entries[:i], entries[i:]) for i in range(1,len(entries))]
        rows = max(options, key=lambda candidate: min(map(clearance, candidate)))
    if min(map(clearance, rows)) < 6*px:
        raise ValueError("Legend item gap is smaller than 6 pt. Shorten labels or adjust margins.")
    row_height = .60*fig.dpi if len(rows) == 1 else .49*fig.dpi
    top = bottom + row_height*len(rows)
    if top+BORDER*px > fig.bbox.height:
        raise ValueError("Legend exceeds figure height")
    x0, y0 = inverse.transform((left, bottom))
    x1, y1 = inverse.transform((right, top))
    frame = Rectangle((x0,y0), x1-x0, y1-y0, transform=fig.transFigure,
                      facecolor=WHITE, edgecolor=BLACK, linewidth=BORDER, zorder=15)
    fig.add_artist(frame)
    artist_rows = []
    for i, row in enumerate(rows):
        center = top-row_height*(i+.5)
        space = clearance(row)
        x = left + inset + space
        artists = []
        for text, color, hatch, marker, width in row:
            if marker:
                fx, fy = inverse.transform((x+glyph/2, center))
                patch = Line2D([fx], [fy], transform=fig.transFigure, marker=marker, linestyle="none",
                               markersize=13, markerfacecolor=color, markeredgecolor=BLACK,
                               markeredgewidth=.8, zorder=16)
                fig.add_artist(patch)
            else:
                fx0, fy0 = inverse.transform((x, center-4*px))
                fx1, fy1 = inverse.transform((x+glyph, center+4*px))
                patch = Rectangle((fx0, fy0), fx1-fx0, fy1-fy0, transform=fig.transFigure,
                                  facecolor=color, edgecolor=BLACK, linewidth=.40, hatch=hatch, zorder=16)
                fig.add_artist(patch)
            text.set_position(inverse.transform((x+glyph+gap, center)))
            text.set_zorder(17)
            artists.append((patch, text))
            x += width+space
        artist_rows.append(artists)
    fig._coco_legends = getattr(fig, "_coco_legends", []) + [(frame, axes, artist_rows)]


def _boxes(fig, renderer):
    px = fig.dpi/72
    texts = []
    for text in fig.findobj(Text):
        if not text.get_visible() or not text.get_text():
            continue
        bounds = text.get_window_extent(renderer)
        if text.axes is not None and text in text.axes.texts and text.get_clip_on():
            area = text.axes.bbox
        else:
            area = fig.bbox
        clearance = 2*px if area is fig.bbox else 0
        if (bounds.x0 < area.x0+clearance or bounds.x1 > area.x1-clearance or
                bounds.y0 < area.y0+clearance or bounds.y1 > area.y1-clearance):
            raise ValueError(f"Clipped text {text.get_text()!r}: {bounds.bounds} vs {area.bounds}")
        if abs(text.get_fontsize()-24) > .001 or to_hex(text.get_color()).upper() != BLACK:
            raise ValueError(f"Unexpected font size or text color: {text.get_text()!r}")
        texts.append((text, bounds))
    for (first, a), (second, b) in combinations(texts, 2):
        if min(a.x1,b.x1)-max(a.x0,b.x0) > 1 and min(a.y1,b.y1)-max(a.y0,b.y0) > 1:
            raise ValueError(f"Overlapping rendered text: {first.get_text()!r} and {second.get_text()!r}")
    for frame, _, rows in getattr(fig, "_coco_legends", []):
        legend_labels = {label for row in rows for _, label in row}
        bounds = frame.get_window_extent(renderer)
        for text, box in texts:
            if text not in legend_labels and bounds.overlaps(box):
                raise ValueError(f"Text overlaps the legend frame: {text.get_text()!r}")


def validate(fig):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    px = fig.dpi/72
    _boxes(fig, renderer)
    axes_info = []
    for ax in fig.axes:
        if not ax.axison:
            continue
        for spine in ax.spines.values():
            if not spine.get_visible() or abs(spine.get_linewidth()-BORDER) > .01:
                raise ValueError("Invalid plot frame")
        y = ax.get_yticks()
        if len(y) >= 2 and not ax.get_yticklabels():
            y = []
        if len(y) >= 2 and ax.get_yscale() == "linear" and not getattr(ax, "_coco_categorical_y", False):
            if not np.allclose([y[0], y[-1]], ax.get_ylim(), rtol=0, atol=1.e-9):
                raise ValueError(f"Y-axis boundary/tick mismatch: {ax.get_ylabel()!r}, {y}, {ax.get_ylim()}")
        axes_info.append({"y_scale":ax.get_yscale(), "major_y_ticks":list(map(float,y)),
                          "y_limits":list(map(float,ax.get_ylim()))})
    legend_gaps = []
    for frame, axes, artist_rows in getattr(fig, "_coco_legends", []):
        rect = frame.get_window_extent(renderer)
        span = [a.get_window_extent(renderer) for a in axes]
        if max(abs(rect.x0-min(b.x0 for b in span)), abs(rect.x1-max(b.x1 for b in span))) > .20*px:
            raise ValueError("Legend frame and plot X spans differ")
        if any(abs(frame.get_linewidth()-s.get_linewidth()) > .01 for a in axes for s in a.spines.values()):
            raise ValueError("Legend and plot strokes differ")
        inner_edges = rect.x0+BORDER*px/2, rect.x1-BORDER*px/2
        for row in artist_rows:
            gaps, prev = [], inner_edges[0]
            for glyph, text in row:
                gaps.append((glyph.get_window_extent(renderer).x0-prev)/px)
                prev = text.get_window_extent(renderer).x1
            gaps.append((inner_edges[1]-prev)/px)
            if min(gaps) < 5.95 or max(gaps)-min(gaps) > .50:
                raise ValueError(f"Legend free spaces differ: {gaps}")
            legend_gaps.append([round(g, 4) for g in gaps])
    size = [float(v)*2.54 for v in fig.get_size_inches()]
    canvases = (fig._coco_size_cm,) if hasattr(fig, "_coco_size_cm") else (SINGLE, DOUBLE)
    if not any(np.allclose(size, canvas, rtol=0, atol=1.e-7) for canvas in canvases):
        raise ValueError(f"Unexpected source canvas: {size}")
    return {"size_cm": size, "axes":axes_info, "legend_gaps_pt":legend_gaps}


def save(fig, stem):
    stem = Path(stem)
    stem.parent.mkdir(parents=True,exist_ok=True)
    info = validate(fig)
    fig.savefig(stem.with_suffix(".pdf"), dpi=300, bbox_inches=None)
    fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches=None)
    RECORDS[str(stem)] = info
    plt.close(fig)


def write_report(path):
    path.write_text(json.dumps({
        "style": "CoCo Style Figure v1.6",
        "requested_font": "Calibri",
        "actual_font": plt.rcParams["font.family"][0],
        "font_size_pt": FONT_SIZE, "palette": PALETTE,
        "plot_border_pt": BORDER, "legend_border_pt": BORDER,
        "major_grid_pt": .60, "reference_line_pt": 2.00,
        "default_data_line_pt": 2.60, "png_dpi": 300,
        "legend_plot_gap_in": .18,
        "figures": {str(Path(name).relative_to(path.parent)):info for name,info in RECORDS.items()},
    }, indent=2)+"\n")


configure()
