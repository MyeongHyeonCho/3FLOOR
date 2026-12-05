"""Team-doc chart (inline rows) for exp4: call MAC composition before/after the exact savings, and per-call saving vs
offline action error for VLM layer reuse vs exp2 expert reuse / step reduction (test calls).
python3 make_site_chart.py > <scratch>/vlm_chart.jsx"""
import json
from pathlib import Path

R = Path(__file__).resolve().parent / "results"
pad = json.loads((R / "pad_check.json").read_text())["summary"]
mp = json.loads((R / "maps.json").read_text())["summary"]
full, val = pad["mac_full_GMAC"], pad["mac_valid_GMAC"]
bars = [{"bar": "지금", "part": "VLM", "g": round(full["vlm"])}, {"bar": "지금", "part": "SigLIP", "g": round(full["siglip"])},
        {"bar": "지금", "part": "expert", "g": round(full["expert"])},
        {"bar": "정확한 절감 후", "part": "VLM", "g": round(pad["mac_valid_minus_dead_last_layer_vlm_GMAC"])},
        {"bar": "정확한 절감 후", "part": "SigLIP", "g": round(val["siglip"])}, {"bar": "정확한 절감 후", "part": "expert", "g": round(val["expert"])}]
SER = {"VA_c1": ("vlm", "VLM 층 재사용", "16층"), "VB_c1": ("vlm", "VLM 층 재사용", "14–16층"), "VC_c1": ("vlm", "VLM 층 재사용", ""),
       "VD_c1": ("vlm", "VLM 층 재사용", "+ 2층"), "M_20": ("exp", "expert 재사용", "M_20"), "M_40": ("exp", "expert 재사용", "M_40"),
       "S8": ("step", "expert step 생략", "S8"), "S6": ("step", "expert step 생략", "S6")}
pts = [{"name": k, "slug": SER[k][0], "series": SER[k][1], "label": SER[k][2], "sav": round(mp[k]["saved_total"] * 100, 1),
        "err": float(f"{mp[k]['err_median']:.2g}")} for k in SER]
data_b = json.dumps(bars, ensure_ascii=False).replace('"', "'")
data_p = json.dumps(pts, ensure_ascii=False).replace('"', "'")
code = (
    "export default () => <claude.Visualize data-claude-component='vlm-saving' sources={{bars:{kind:'data', data:" + data_b + "}, pts:{kind:'data', data:" + data_p + "}}}>"
    "{({bars, pts, datum}) => { "
    "const parts = ['VLM', 'SigLIP', 'expert']; const pc = p => p === 'VLM' ? 'var(--cds-chart-categorical-2)' : p === 'SigLIP' ? 'var(--cds-chart-categorical-3)' : 'var(--cds-chart-categorical-1)'; "
    "const names = ['지금', '정확한 절감 후']; const xb = g => 110 + g / 2600 * 230; "
    "const tot = n => bars.filter(b => b.bar === n).reduce((s, b) => s + b.g, 0); "
    "const sc = s => s === 'vlm' ? 'var(--cds-chart-categorical-2)' : s === 'exp' ? 'var(--cds-chart-categorical-1)' : 'var(--cds-chart-muted)'; "
    "const xs = v => 450 + v / 18 * 270; const ys = v => 330 - (Math.log10(v) + 6) / 4 * 240; "
    "const ser = ['vlm', 'exp', 'step']; const sname = s => s === 'vlm' ? 'VLM 재사용' : s === 'exp' ? 'expert 재사용' : 'expert step 생략'; const lx = [455, 545, 645]; "
    "return <svg viewBox='0 0 760 410' role='img' aria-label='VLM이 연산의 79%를 차지하고, padding 제거와 마지막 층 생략만으로 33%가 줄며, 호출 간 재사용은 마지막 층 근처에서만 오차가 작다' fontSize='12'>"
    "<text data-claude-text-id='title' x='20' y='26' fontSize='15' fontWeight='600' fill='var(--cds-text-primary)'>VLM: 정확한 절감이 크고, 호출 간 재사용은 마지막 층 근처만 된다</text>"
    "<text data-claude-text-id='subtitle' x='20' y='48' fill='var(--cds-text-secondary)'>π0.5 호출 1회(batch 1) 연산량과, 재사용 호출 1회당 절감 대비 action 오차(test 126 call 중앙값)</text>"
    # panel 1
    "<text data-claude-text-id='p1-label' x='20' y='86' fontWeight='600' fill='var(--cds-text-primary)'>호출 1회 연산량 (GMAC)</text>"
    "<g data-claude-anchor='bars'>{names.map((n, i) => { let acc = 0; const y = 120 + i * 90; return <g key={n}><text x='100' y={y + 18} textAnchor='end' fill='var(--cds-text-secondary)'>{n}</text>"
    "{parts.map(p => { const b = bars.find(r => r.bar === n && r.part === p); const x0 = xb(acc); acc += b.g; return <rect key={p} x={x0} y={y} width={Math.max(xb(acc) - x0 - 2, 1)} height='28' rx='3' fill={pc(p)} {...datum(b, 'g')}><title>{`${n} · ${p}: ${b.g} GMAC`}</title></rect>; })}"
    "<text x={xb(tot(n)) + 6} y={y + 18} fill='var(--cds-text-primary)'>{`${tot(n)}`}</text></g>; })}"
    "<text x='110' y='292' fill='var(--cds-text-secondary)'>{`−${Math.round((1 - tot(names.at(1)) / tot(names.at(0))) * 100)}% (padding token 제거 + 마지막 층 생략, 오차는 수치 잡음 수준)`}</text></g>"
    "<g data-claude-anchor='bar-legend'>{parts.map((p, i) => <g key={p}><rect x={110 + i * 80} y='310' width='10' height='10' rx='2' fill={pc(p)}/><text x={124 + i * 80} y='319' fill='var(--cds-text-primary)'>{p}</text></g>)}</g>"
    # panel 2
    "<text data-claude-text-id='p2-label' x='450' y='86' fontWeight='600' fill='var(--cds-text-primary)'>절감 vs action 오차 중앙값</text>"
    "<g data-claude-anchor='sc-axis'>{[-6, -5, -4, -3, -2].map(e => <g key={e}><line x1='450' x2='720' y1={ys(10 ** e)} y2={ys(10 ** e)} stroke='var(--cds-chart-grid)'/><text x='442' y={ys(10 ** e) + 4} textAnchor='end' fill='var(--cds-text-secondary)'>{`1e${e}`}</text></g>)}"
    "{[0, 5, 10, 15].map(v => <text key={v} x={xs(v)} y='350' textAnchor='middle' fill='var(--cds-text-secondary)'>{`${v}%`}</text>)}"
    "<text x='585' y='368' textAnchor='middle' fill='var(--cds-text-secondary)'>재사용 호출 1회당 절감 (호출 전체 연산 대비)</text></g>"
    "<g data-claude-anchor='sc-lines'>{ser.map(s => { const ps = pts.filter(p => p.slug === s).sort((a, b) => a.sav - b.sav); return <polyline key={s} points={ps.map(p => `${xs(p.sav)},${ys(p.err)}`).join(' ')} fill='none' stroke={sc(s)} strokeWidth='2'/>; })}</g>"
    "<g data-claude-anchor='sc-points'>{pts.map(p => <g key={p.name}><circle cx={xs(p.sav)} cy={ys(p.err)} r='5' fill={sc(p.slug)} stroke='var(--cds-surface-default)' strokeWidth='2' {...datum(p, 'err')}><title>{`${p.series} ${p.label}: 절감 ${p.sav}%, 오차 중앙값 ${p.err.toExponential(1)}`}</title></circle>"
    "{p.slug === 'vlm' && p.label ? <text x={p.name === 'VB_c1' ? xs(p.sav) - 9 : xs(p.sav) + 9} y={ys(p.err) + 4} textAnchor={p.name === 'VB_c1' ? 'end' : 'start'} fill='var(--cds-text-secondary)'>{p.label}</text> : null}</g>)}</g>"
    "<g data-claude-anchor='sc-legend'>{ser.map((s, i) => <g key={s}><circle cx={lx.at(i)} cy='392' r='5' fill={sc(s)}/><text x={lx.at(i) + 9} y='396' fill='var(--cds-text-primary)'>{sname(s)}</text></g>)}</g>"
    "</svg>; }}</claude.Visualize>;"
)
print(code)
