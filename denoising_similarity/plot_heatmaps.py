"""Render one measured capture using the heatmap rules in CoCo Style v1.6."""
import argparse
import csv
from html import escape
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
from matplotlib import font_manager, pyplot as plt
from matplotlib.colors import FuncNorm
from matplotlib.patches import Rectangle
from matplotlib.text import Text
import numpy as np

from similarity import matrices_from_grams


CANVAS_CM = (37.41, 12.42)
FONT_PT = 24
SPINE_PT = 1.20
COMPONENT_NAMES = {'attention': 'Attention', 'mlp': 'MLP'}
SCALE_VALUES = [-1, 0, .5, .8, .9, 1]
SCALE_LEVELS = [0, .13, .27, .42, .60, 1]


def select_font():
    for family in ('Calibri', 'Carlito', 'Liberation Sans', 'DejaVu Sans'):
        try:
            font_manager.findfont(family, fallback_to_default=False)
            return family
        except ValueError:
            pass
    raise RuntimeError('No supported font found')


def validate_text(fig, ax, cell_labels):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    clearance = 2 * fig.dpi / 72
    texts = [t for t in fig.findobj(Text) if t.get_visible() and t.get_text()]
    boxes = [(t, t.get_window_extent(renderer)) for t in texts]
    for text, box in boxes:
        if (box.x0 < clearance or box.y0 < clearance or box.x1 > fig.bbox.x1 - clearance
                or box.y1 > fig.bbox.y1 - clearance):
            raise ValueError(f'Text extends outside figure: {text.get_text()}')
    for i, (text, box) in enumerate(boxes):
        for other, other_box in boxes[i + 1:]:
            if box.overlaps(other_box):
                raise ValueError(f'Overlapping text: {text.get_text()} / {other.get_text()}')
    for label in cell_labels:
        x, y = label.get_position()
        lo = ax.transData.transform((x - 0.5, y - 0.5)) + clearance
        hi = ax.transData.transform((x + 0.5, y + 0.5)) - clearance
        box = label.get_window_extent(renderer)
        if box.x0 < lo[0] or box.x1 > hi[0] or box.y0 < lo[1] or box.y1 > hi[1]:
            raise ValueError(f'Annotation extends outside cell ({x}, {y}): {label.get_text()}')


def draw_heatmap(values, steps, output, caption):
    k = len(steps)
    fig = plt.figure(figsize=tuple(cm / 2.54 for cm in CANVAS_CM), facecolor='white')
    # Express the plot as a physical square on the specified wide canvas.
    height = 0.67
    width = height * CANVAS_CM[1] / CANVAS_CM[0]
    left, bottom = 0.40 - width / 2, 0.29
    ax = fig.add_axes((left, bottom, width, height), facecolor='white')
    cax = fig.add_axes((left + width + 0.025, bottom, 0.024, height))
    # Reserve more shades for highly similar vectors. Both endpoints and
    # intermediate ticks appear on the same scale in every exported panel.
    norm = FuncNorm((lambda v: np.interp(v, SCALE_VALUES, SCALE_LEVELS),
                     lambda v: np.interp(v, SCALE_LEVELS, SCALE_VALUES)), vmin=-1.0, vmax=1.0)
    cmap = matplotlib.colormaps['gray'].with_extremes(bad='white')
    boundaries = np.arange(k + 1) - 0.5
    raster = ax.pcolormesh(boundaries, boundaries, values, norm=norm, cmap=cmap,
                           shading='flat', antialiased=False)
    for coordinate in boundaries[1:-1]:
        ax.axvline(coordinate, lw=0.38, color='black')
        ax.axhline(coordinate, lw=0.38, color='black')
    for y, x in np.argwhere(np.isnan(values)):
        ax.add_patch(Rectangle((x - .5, y - .5), 1, 1, hatch='//', facecolor='none',
                               edgecolor='black', lw=0))
    ax.set_xticks(np.arange(k), labels=steps)
    ax.set_yticks(np.arange(k), labels=steps)
    ax.set(xlim=(-0.5, k - 0.5), ylim=(-0.5, k - 0.5), aspect='equal')
    ax.set_xlabel('Denoising step', fontweight='bold', labelpad=5)
    ax.set_ylabel('Denoising step', fontweight='bold', labelpad=5)
    ax.tick_params(length=4, width=1, pad=4)
    scale = fig.colorbar(raster, cax=cax, ticks=SCALE_VALUES,
                         format=matplotlib.ticker.StrMethodFormatter('{x:g}'))
    scale.set_label('Cosine similarity', fontweight='bold', labelpad=12)
    scale.outline.set_linewidth(SPINE_PT)
    scale.outline.set_edgecolor('black')
    for spine in ax.spines.values():
        spine.set(linewidth=SPINE_PT, color='black')
    fig.text(0.40, 0.035, caption, ha='center', va='bottom', weight='bold')

    labels = []
    for precision in ((3, 2) if k <= 5 else ()):
        for y, x in np.argwhere(np.isfinite(values)):
            label = f'{values[y, x]:.{precision}f}'.replace('0.', '.').replace('-', '−')
            # Black text stays legible over dark gray cells with a white backing.
            labels.append(ax.text(x, y, label, ha='center', va='center',
                                  bbox={'facecolor': 'white', 'edgecolor': 'none', 'pad': 0.8}))
        # Preserve 24 pt. Use CSV/HTML for more digits and for denser matrices.
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        clearance = 4 * fig.dpi / 72
        if all(t.get_window_extent(renderer).width + clearance <= ax.bbox.width / k
               for t in labels):
            break
        for text in labels:
            text.remove()
        labels.clear()
    validate_text(fig, ax, labels)
    fig.savefig(output.with_suffix('.pdf'), facecolor='white', transparent=False)
    fig.savefig(output.with_suffix('.png'), facecolor='white', transparent=False, dpi=300)
    plt.close(fig)
    return precision if labels else None


def write_csv(path, matrix, steps):
    with path.open('w', newline='') as output:
        rows = csv.writer(output)
        rows.writerow(['row step / column step', *steps])
        for step, values in zip(steps, matrix):
            rows.writerow([step, *('NaN' if np.isnan(v) else repr(float(v)) for v in values)])


def render_capture(directory):
    manifest = json.loads((directory / 'manifest.json').read_text())
    with np.load(directory / 'matrices.npz', allow_pickle=False) as capture:
        data = {key: capture[key] for key in capture.files}
    steps, layers, components = (manifest[k] for k in ('step_indices', 'layer_indices', 'component_order'))
    if (steps != list(range(len(steps))) or layers != list(range(len(layers)))
            or components != ['attention', 'mlp']):
        raise ValueError('Capture indices or component order do not match the plot schema')
    gram = data['component_gram']
    if gram.shape != (len(layers), 2, len(steps), len(steps)):
        raise ValueError(f'Unexpected Gram shape: {gram.shape}')
    for key, expected in matrices_from_grams(gram).items():
        np.testing.assert_allclose(data[key], expected, rtol=0, atol=1e-12, equal_nan=True)
        np.testing.assert_allclose(data[key], data[key].swapaxes(-1, -2), rtol=0, atol=1e-12, equal_nan=True)
        diagonal = np.diagonal(data[key], axis1=-2, axis2=-1)
        np.testing.assert_allclose(diagonal[np.isfinite(diagonal)], 1.0, rtol=0, atol=1e-12)

    font = select_font()
    options = {'font.family': font, 'font.size': FONT_PT, 'text.color': 'black',
               'pdf.fonttype': 42, 'axes.labelcolor': 'black', 'axes.edgecolor': 'black',
               'xtick.color': 'black', 'ytick.color': 'black', 'axes.grid': False}
    figures = []

    def emit(relative, matrix, caption):
        path = directory / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        annotated = draw_heatmap(matrix, steps, path, caption)
        write_csv(path.with_suffix('.csv'), matrix, steps)
        off_diagonal = matrix[~np.eye(len(steps), dtype=bool)]
        finite = off_diagonal[np.isfinite(off_diagonal)]
        figures.append({'stem': relative, 'caption': caption, 'cell_annotation_decimals': annotated,
                        'off_diagonal_min': float(finite.min()) if finite.size else None,
                        'off_diagonal_max': float(finite.max()) if finite.size else None})

    with plt.rc_context(options):
        emit('overall/attention_and_mlp', data['all'], 'All layers · attention and MLP')
        for component in components:
            emit(f'by_component/{component}', data[component], f'All layers · {COMPONENT_NAMES[component]}')
        for layer in layers:
            folder = f'by_layer/layer_{layer:02d}'
            emit(f'{folder}/attention_and_mlp', data['by_layer'][layer],
                 f'Layer {layer} · attention and MLP')
            for j, component in enumerate(components):
                emit(f'{folder}/{component}', data['by_layer_component'][layer, j],
                     f'Layer {layer} · {COMPONENT_NAMES[component]}')

    figure_report = {'style': 'CoCo Style Figure v1.6, §6.6 heatmap',
                     'canvas_cm': list(CANVAS_CM), 'font_pt': FONT_PT, 'font': font,
                     'plot_and_colorbar_spine_pt': SPINE_PT, 'png_dpi': 300,
                     'color_scale': {'range': [-1, 1], 'colormap': 'black to white',
                                     'interpolation': 'piecewise linear',
                                     'value_knots': SCALE_VALUES, 'grayscale_knots': SCALE_LEVELS},
                     'categorical_axis': 'Zero-based denoising indices at cell centers. Row 0 at bottom.',
                     'undefined': 'NaN in CSV/NPZ, hatched cell in plot.',
                     'annotations': 'Two or three decimals at 24 pt when they fit. CSV has full precision.',
                     'validated': ['cosine reconstruction', 'matrix symmetry', 'unit diagonals',
                                   'renderer text bounds', 'renderer text overlaps'],
                     'figures': figures}
    (directory / 'figure_manifest.json').write_text(json.dumps(figure_report, indent=2) + '\n')
    write_capture_index(directory, manifest, figures, data['all'])
    print(f'{directory}: {len(figures)} figures (PDF, PNG, CSV), {font} {FONT_PT} pt', flush=True)


def write_capture_index(directory, manifest, figures, overall):
    meta = manifest['metadata']
    label = str(meta.get('model', meta.get('model_label', directory.name)))
    rows = []
    for f in figures:
        p = escape(f['stem'], quote=True)
        limits = (f"{f['off_diagonal_min']:.6f} … {f['off_diagonal_max']:.6f}"
                  if f['off_diagonal_min'] is not None else '—')
        rows.append(f'<tr><th scope="row">{escape(f["caption"])}</th><td>{limits}</td>'
                    f'<td><a href="{p}.png">PNG</a> · <a href="{p}.pdf">PDF</a> · <a href="{p}.csv">CSV</a></td></tr>')
    shape = f'{len(manifest["step_indices"])} steps × {len(manifest["layer_indices"])} layers'
    task = f'{meta.get("benchmark", "")} · {meta.get("task", meta.get("task_description", ""))}'
    steps = manifest['step_indices']
    matrix_header = ''.join(f'<th scope="col">{i}</th>' for i in steps)
    matrix_rows = []
    for i, values in zip(steps, overall):
        cells = ''.join(f'<td>{v:.6f}</td>' if np.isfinite(v) else '<td>NaN</td>' for v in values)
        matrix_rows.append(f'<tr><th scope="row">{i}</th>{cells}</tr>')
    content = f'''<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>{escape(label)} – denoising similarity</title>
<style>
body{{max-width:68rem;margin:2rem auto;padding:0 1rem;font:16px/1.5 system-ui,sans-serif;color:#000;background:#fff}}
img{{width:100%;height:auto;border:1px solid #000}} table{{border-collapse:collapse;width:100%}}
td,th{{border-bottom:1px solid #ddd;padding:.35rem .65rem;text-align:left}}
.matrix{{overflow:auto}} .matrix td{{font-variant-numeric:tabular-nums}}
</style>
<h1>{escape(label)}</h1><p>{escape(task)} · {shape}</p>
<p><a href="manifest.json">Capture provenance</a> · <a href="matrices.npz">Matrices</a> · <a href="figure_manifest.json">Figure settings</a></p>
<a href="overall/attention_and_mlp.pdf"><img src="overall/attention_and_mlp.png" alt="Cosine heatmap of attention and MLP outputs across all layers"></a>
<details><summary>All-layer cosine values</summary><div class="matrix"><table>
<thead><tr><th>Step</th>{matrix_header}</tr></thead><tbody>{''.join(matrix_rows)}</tbody></table></div></details>
<p>The shared grayscale spans −1 to 1 and assigns more shades to the interval from 0.9 to 1.</p>
<table><thead><tr><th>Outputs</th><th>Off-diagonal range</th><th>Files</th></tr></thead>
<tbody>{''.join(rows)}</tbody></table></html>'''
    (directory / 'index.html').write_text(content + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('captures', type=Path, nargs='+', metavar='CAPTURE_DIRECTORY')
    args = parser.parse_args()
    for directory in args.captures:
        render_capture(directory)
