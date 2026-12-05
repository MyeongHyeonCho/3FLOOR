"""Render an evaluated 3FLOOR map from the calibration JSON, without interpolating cells."""
import argparse
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import FancyBboxPatch, Patch

def render(path, output, title, layers):
    config = json.loads(path.read_text())
    steps = int(config.get("steps", 10))
    if "plan" in config:
        cells = [tuple(cell) for cell in config["plan"]]
    else:
        cells = [(step, code // 2, ("attn", "mlp")[code % 2]) for step, code in config["cells"]]
    selected = set(cells)
    if len(cells) != len(selected) or any(not (0 <= k < steps and 0 <= l < layers and m in ("attn","mlp")) for k,l,m in cells):
        raise ValueError("Invalid cell in reuse map")
    fraction = next((config[key] for key in ("saved_within_schedule", "saved_expert_mac", "saved_nominal") if key in config), None)
    if fraction is None:
        raise ValueError("Missing expert MAC saving")
    fg, blue, grey = "#222c39", "#2f76cf", "#e9e9e6"
    fig, ax = plt.subplots(figsize=(max(8.4, steps * .8 + 3), layers*.34 + 2.6))
    fig.subplots_adjust(top=1-1.18/fig.get_figheight(), bottom=.62/fig.get_figheight(), left=.09, right=.80)
    ax.set_xlim(-.5, steps-.5)
    ax.set_ylim(-.5, layers-.5)
    ax.invert_yaxis()
    ax.set_xticks(range(steps))
    ax.set_yticks(range(layers), labels=[f"L{i}" for i in range(layers)])
    ax.xaxis.tick_top()
    ax.tick_params(length=0, labelcolor=fg)
    for side in ax.spines.values():
        side.set_visible(False)
    with output.with_suffix(".csv").open("w",newline="") as csvfile:
        writer=csv.writer(csvfile)
        writer.writerow(("step","layer","branch","reused"))
        for layer in range(layers):
            for step in range(steps):
                for offset,module in enumerate(("attn","mlp")):
                    used=(step,layer,module) in selected
                    writer.writerow((step,layer,module,int(used)))
                    rect=FancyBboxPatch((step-.44,layer-.44+offset*.45),.88,.405,boxstyle="round,pad=0,rounding_size=0.035",linewidth=0,facecolor=blue if used else grey)
                    ax.add_patch(rect)
    kr=FontProperties(fname="/usr/share/fonts/truetype/nanum/NanumGothic.ttf")
    bkr=FontProperties(fname="/usr/share/fonts/truetype/nanum/NanumGothicBold.ttf")
    a = sum(m=="attn" for _,_,m in selected)
    fig.text(.045,1-.2/fig.get_figheight(),title,fontproperties=bkr,fontsize=17,va="top",color=fg)
    fig.text(.045,1-.59/fig.get_figheight(),f"{steps} steps × {layers} layers  |  재사용 {len(selected)}/{steps*layers*2}칸   ·   attention {a}   ·   MLP {len(selected)-a}   |   expert MAC 절감 {100*fraction:.2f}%",fontproperties=kr,fontsize=10,va="top",color=fg)
    ax.text(1.03,.94,"위  attention\n아래  MLP",transform=ax.transAxes,fontproperties=kr,va="top",color=fg)
    ax.legend(handles=[Patch(color=blue,label="재사용"),Patch(color=grey,label="계산")],loc="upper left",bbox_to_anchor=(1.005,.84),prop=kr,frameon=False)
    for k in range(steps):
        n=sum(step==k for step,_,_ in selected)
        ax.text(k,layers-.11,f"{n}/{2*layers}",ha="center",va="center",fontsize=9,color=fg,clip_on=False)
    for suffix in (".png",".pdf"):
        fig.savefig(output.with_suffix(suffix),dpi=180,facecolor="white")
    plt.close(fig)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("map",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--title",required=True)
    parser.add_argument("--layers",required=True,type=int)
    args=parser.parse_args()
    render(args.map,args.output,args.title,args.layers)
