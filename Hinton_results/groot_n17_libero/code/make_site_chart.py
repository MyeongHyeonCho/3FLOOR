"""Builds the team-doc chart module (inline rows) for the GR00T SR + offline-error comparison from results/sr_report.json.
python3 make_site_chart.py > <scratch>/groot_chart.jsx"""
import json
from pathlib import Path

R = Path(__file__).resolve().parent / "results"
rep = json.loads((R / "sr_report.json").read_text())
SER = {"base4": ("base", "4-step 기준"), "S3": ("step", "step 생략"), "S2": ("step", "step 생략"),
       "M_P1": ("reuse", "연산 생략"), "P_2": ("reuse", "연산 생략")}
rows = []
for r in rep["rows"]:
    if r["name"] not in SER:
        continue
    slug, series = SER[r["name"]]
    rows.append({"name": r["name"], "slug": slug, "series": series, "level": round(r["saved"] * 100, 1), "success": r["success"], "n": r["n"],
                 "p": round(r["p_vs_base"], 2) if r["p_vs_base"] is not None else 1, "err": float(f"{r['off_median']:.3g}") if r["off_median"] else 0})
data = json.dumps(rows, ensure_ascii=False).replace('"', "'")
code = (
    "export default () => <claude.Visualize data-claude-component='groot-step-vs-reuse' sources={{rows:{kind:'data', data:" + data + "}}}>"
    "{({rows, datum}) => { "
    "const base = rows.find(r => r.slug === 'base'); const b = base.success / base.n * 100; const pts = rows.filter(r => r.slug !== 'base'); "
    "const pct = r => r.success / r.n * 100; "
    "const wil = (k, n) => { const z = 1.96, p = k / n, d = 1 + z * z / n, c = (p + z * z / (2 * n)) / d, h = z * Math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d; return {lo: (c - h) * 100, hi: (c + h) * 100}; }; "
    "const col = s => s === 'reuse' ? 'var(--cds-chart-categorical-1)' : 'var(--cds-chart-muted)'; "
    "const grp = r => r.level < 37 ? 0 : 1; const gx = [130, 260]; const off = s => s === 'reuse' ? 22 : -22; "
    "const y1 = v => 330 - (v - 70) / 30 * 240; "
    "const lg = v => Math.log10(v); const y2 = v => 330 - (lg(v) - (-6)) / 3 * 240; "
    "const gx2 = [520, 650]; "
    "const lvl = g => pts.filter(r => grp(r) === g); "
    "const ratio = g => { const s = lvl(g).find(r => r.slug === 'step'), u = lvl(g).find(r => r.slug === 'reuse'); return s.err / u.err; }; "
    "return <svg viewBox='0 0 760 400' role='img' aria-label='GR00T N1.7: 성공률은 두 방법이 같고, action 오차는 연산 생략이 훨씬 작다' fontSize='12'>"
    "<text data-claude-text-id='title' x='20' y='26' fontSize='15' fontWeight='600' fill='var(--cds-text-primary)'>GR00T N1.7: 성공률은 두 방법이 같고, action 오차는 연산 생략이 훨씬 작다</text>"
    "<text data-claude-text-id='subtitle' x='20' y='48' fill='var(--cds-text-secondary)'>LIBERO-10, 같은 (task, seed)로 짝지은 비교. 왼쪽 = 성공률(세로선 95% CI), 오른쪽 = offline action 오차 중앙값(로그)</text>"
    # panel 1 SR
    "<g data-claude-anchor='sr-axis'>{[70, 80, 90, 100].map(v => <g key={v}><line x1='70' x2='320' y1={y1(v)} y2={y1(v)} stroke='var(--cds-chart-grid)'/><text x='62' y={y1(v) + 4} textAnchor='end' fill='var(--cds-text-secondary)'>{`${v}%`}</text></g>)}"
    "{[0, 1].map(g => <text key={g} x={gx.at(g)} y='352' textAnchor='middle' fill='var(--cds-text-secondary)'>{`절감 ${g ? '50' : '25'}%`}</text>)}"
    "<text data-claude-text-id='sr-label' x='195' y='80' textAnchor='middle' fontWeight='600' fill='var(--cds-text-primary)'>성공률</text></g>"
    "<g data-claude-anchor='baseline'><line x1='70' x2='320' y1={y1(b)} y2={y1(b)} stroke='var(--cds-chart-reference)' strokeDasharray='4 4' {...datum(base, 'success')}><title>{`4-step 기준: ${base.success}/${base.n} = ${b.toFixed(1)}%`}</title></line>"
    "<text x='195' y={y1(b) - 6} textAnchor='middle' fill='var(--cds-text-secondary)'>{`기준 ${b.toFixed(1)}%`}</text></g>"
    "<g data-claude-anchor='sr-points'>{pts.map(r => { const ci = wil(r.success, r.n); const cx = gx.at(grp(r)) + off(r.slug); return <g key={r.name}>"
    "<line x1={cx} x2={cx} y1={y1(ci.lo)} y2={y1(ci.hi)} stroke={col(r.slug)} strokeWidth='2' strokeOpacity='0.45'/>"
    "<circle cx={cx} cy={y1(pct(r))} r='5' fill={col(r.slug)} {...datum(r, 'success')}><title>{`${r.name} (${r.series}, 절감 ${r.level}%): ${r.success}/${r.n} = ${pct(r).toFixed(1)}%, 95% CI ${ci.lo.toFixed(1)}–${ci.hi.toFixed(1)}%, 기준 대비 McNemar p = ${r.p}`}</title></circle>"
    "<text x={cx} y={y1(ci.lo) + 14} textAnchor='middle' fill='var(--cds-text-secondary)'>{r.name}</text></g>; })}</g>"
    # panel 2 error
    "<g data-claude-anchor='err-axis'>{[-6, -5, -4, -3].map(e => <g key={e}><line x1='440' x2='720' y1={y2(10 ** e)} y2={y2(10 ** e)} stroke='var(--cds-chart-grid)'/><text x='432' y={y2(10 ** e) + 4} textAnchor='end' fill='var(--cds-text-secondary)'>{`1e${e}`}</text></g>)}"
    "{[0, 1].map(g => <text key={g} x={gx2.at(g)} y='352' textAnchor='middle' fill='var(--cds-text-secondary)'>{`절감 ${g ? '50' : '25'}%`}</text>)}"
    "<text data-claude-text-id='err-label' x='580' y='80' textAnchor='middle' fontWeight='600' fill='var(--cds-text-primary)'>offline action 오차 중앙값</text></g>"
    "<g data-claude-anchor='err-bars'>{pts.map(r => { const cx = gx2.at(grp(r)) + off(r.slug); return <rect key={r.name} x={cx - 14} y={y2(r.err)} width='28' height={330 - y2(r.err)} rx='4' fill={col(r.slug)} {...datum(r, 'err')}><title>{`${r.name} (${r.series}): 오차 중앙값 ${r.err.toExponential(1)}`}</title></rect>; })}"
    "{[0, 1].map(g => <text key={g} x={gx2.at(g)} y={y2(Math.max(...lvl(g).map(r => r.err))) - 10} textAnchor='middle' fontWeight='600' fill='var(--cds-text-primary)'>{`${ratio(g).toFixed(0)}배 차이`}</text>)}</g>"
    "<g data-claude-anchor='legend'><circle cx='450' cy='378' r='5' fill='var(--cds-chart-muted)'/><text x='460' y='382' fill='var(--cds-text-primary)'>step 생략 (S3, S2)</text>"
    "<circle cx='590' cy='378' r='5' fill='var(--cds-chart-categorical-1)'/><text x='600' y='382' fill='var(--cds-text-primary)'>연산 생략 (M_P1, P_2)</text></g>"
    "</svg>; }}</claude.Visualize>;"
)
print(code)
