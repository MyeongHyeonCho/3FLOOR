"""Compare step-gap cosine distributions from the completed calibration rollouts."""
import argparse
import csv
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from coco_style import BLACK, RED, axis, caption, layout, legend, nice_ticks, save, ticks, write_report

PAIR = {"pi-libero": (10, 18, "π0.5 (10 steps)"),
        "gr00t-libero": (4, 32, "GR00T N1.6 (4 steps)")}
BRANCHES = ("attn", "mlp")


def quantiles(values, weights):
    arr = np.concatenate(values)
    w = np.concatenate(weights)
    valid = np.isfinite(arr)
    if not np.all(valid) or not len(arr):
        raise ValueError("The calibration score distribution has missing or invalid entries")
    order = np.argsort(arr, kind="stable")
    fmt = np.cumsum(w[order])
    rank = np.searchsorted(fmt, (.10 - 1e-12, .50 - 1e-12, .90 - 1e-12))
    return len(arr), arr[order][rank]


def summaries(root):
    rows = []
    manifest = json.loads((root/"plan.json").read_text())
    for pair, (steps, layers, _) in PAIR.items():
        keys = list(product(range(1,steps),BRANCHES))
        vals = {key:[] for key in keys}
        weights = {key:[] for key in keys}
        planned = manifest[pair]["profile"]
        for job in planned:
            path = root/pair/"profile"/job["id"]
            rec = json.loads((path/"episode.json").read_text())
            groups = {key:[] for key in keys}
            with (path/"samples.csv").open() as f:
                for row in csv.DictReader(f):
                    key = (int(row["step"])-int(row["ref_step"]),row["branch"])
                    groups[key].append(float(row["cosine"]))
            for key, value in groups.items():
                expected = rec["calls"] * layers * (steps-key[0])
                if len(value)!=expected:
                    raise ValueError(f"{path} {key}: expected {expected} scores")
                vals[key].append(np.asarray(value))
                weights[key].append(np.full(expected,1/(len(planned)*expected)))
        for (gap,branch) in keys:
            count,(p10,p50,p90) = quantiles(vals[gap,branch],weights[gap,branch])
            rows.append(dict(pair=pair,gap=gap,branch=branch,n=count,p10=p10,p50=p50,p90=p90))
    return rows


def plot(rows):
    fig,axs = layout(2,left=.08,right=.96,bottom=.27,top=.77,gap=.09)
    y = nice_ticks(min(float(r["p10"]) for r in rows)-.03, max(float(r["p10"]) for r in rows)+.02)
    for i,(ax,(pair,(steps,_,title))) in enumerate(zip(axs,PAIR.items(),strict=True)):
        axis(ax,"both")
        for branch,color,marker in zip(BRANCHES,(BLACK,RED),("o","s"),strict=True):
            data = [r for r in rows if r["pair"]==pair and r["branch"]==branch]
            ax.plot([r["gap"] for r in data],[r["p10"] for r in data],
                    color=color,marker=marker,markersize=13,markeredgecolor=BLACK,
                    markeredgewidth=.80,linewidth=2.60,zorder=3)
        ticks(ax,[1,3,5,7,9] if steps==10 else [1,2,3],"x")
        ticks(ax,y)
        ax.set_xlabel("Denoising step gap")
        ax.set_ylabel("Output cosine (P10)")
        caption(ax,f"({chr(97+i)}) {title}")
    legend(fig,axs,[("Attention",BLACK,None,"o"),("MLP",RED,None,"s")])
    return fig


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results",type=Path,default=HERE)
    parser.add_argument("--out",type=Path,required=True)
    opts=parser.parse_args()
    opts.out.mkdir(parents=True,exist_ok=True)
    rows = summaries(opts.results)
    with (opts.out/"profile_cosine_by_gap.csv").open("w",newline="") as f:
        writer = csv.DictWriter(f,list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    save(plot(rows),opts.out/"07_calibration_cosine_by_step_gap")
    write_report(opts.out/"profile-coco-validation.json")


if __name__=="__main__":
    main()
