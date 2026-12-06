"""DiTPA-tau ladder below the plan's tau grid (user request 12-06 20:40: "GR00T도 threshold를 조정하며 하나씩 뺀 조건").
The plan's grid 0.900-0.995 gives GR00T only {}, {1}, {1,3}. This extends rule A/B down to 0.500 (same P10 profile, same
candidate rule, same recheck) and writes:
  results/<pair>/tau/tau_sweep_ext.csv   every tau in 0.500-0.995, D_tau rows for both rules
  results/<pair>/tau/ladder_A.json       distinct rule-A D_tau maps, each named after the highest tau that gives it
  maps/<pair>/tau/ditpa_dtauXXXX_A.json  maps for the ladder (existing names are rewritten byte-identically)
The plan's main condition (fit_tau.py, grid 0.900-0.995) is NOT changed.
  python3 fit_tau_ext.py --pairs gr00t-libero gr00t-robocasa pi-libero
sel MSE = median offline MSE on the selection calls (pi0.5: exp2 train 140, GR00T: calibration).
"""
import argparse, csv, json
import fit_tau as T

TAUS = [round(0.500 + 0.005 * i, 3) for i in range(100)]   # 0.500 .. 0.995


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", nargs="+", default=["gr00t-libero", "gr00t-robocasa"])
    a = ap.parse_args()
    for pair in a.pairs:
        n, L = T.SPEC[pair]
        q, src = T.q10_from_floor(pair) if pair in ("pi-libero", "gr00t-libero") else T.q10_from_subsets(pair)
        fit = json.loads((T.HERE / "maps" / pair / f"ditpa_fit_{pair}.json").read_text())
        mse1 = {r["step"]: r["mse_skip_median"] for r in fit["step_table"]}
        om = T.offline_mse(pair).get("train" if pair == "pi-libero" else "calib", {})
        rows, ladder = [], {}
        for agg in ("mean", "min"):
            for tau in TAUS:
                cand = T.candidates(q, n, L, tau, agg)
                keep, dropped = T.recheck(q, n, L, tau, agg, set(cand))
                s = frozenset(keep)
                rows.append({"pair": pair, "tau": f"{tau:.3f}", "rule": "A" if agg == "mean" else "B",
                             "candidates": " ".join(map(str, cand)), "reuse_steps": " ".join(map(str, keep)),
                             "dropped_on_recheck": " ".join(map(str, dropped)), "saving_cells": round(len(keep) / n, 4),
                             "sel_mse_median": float(T.np.median(om[s])) if s in om else ""})
                if agg == "mean" and keep:
                    best = ladder.get(s)
                    if best is None or tau > best[0]:
                        ladder[s] = (tau, cand, dropped)
        out = T.HERE / "results" / pair / "tau"
        with (out / "tau_sweep_ext.csv").open("w", newline="") as f:
            wr = csv.DictWriter(f, list(rows[0]))
            wr.writeheader()
            wr.writerows(rows)
        lad = []
        for s, (tau, cand, dropped) in sorted(ladder.items(), key=lambda x: (len(x[0]), -x[1][0])):
            rank = sorted(cand, key=lambda k: (mse1[k], k))
            name = T.tname(tau, "mean")
            T.write_map(pair, q, src, n, L, tau, "mean", cand, [[k, mse1[k]] for k in rank], sorted(s), dropped, name)
            taus = [float(r["tau"]) for r in rows if r["rule"] == "A" and r["reuse_steps"] == " ".join(map(str, sorted(s)))]
            lad.append({"map": name, "steps": sorted(s), "tau_range": [min(taus), max(taus)], "saving_cells": len(s) / n,
                        "sel_mse_median": float(T.np.median(om[s])) if s in om else None,
                        "contiguous": sorted(s) == list(range(1, len(s) + 1))})
        (out / "ladder_A.json").write_text(json.dumps({"pair": pair, "rule": "A (cell mean)", "taus": [TAUS[0], TAUS[-1]],
                                                       "ladder": lad}, indent=1))
        print(f"== {pair} rule A ladder:")
        for x in lad:
            print(f"  {x['map']}: steps {x['steps']} tau {x['tau_range'][0]:.3f}-{x['tau_range'][1]:.3f} "
                  f"saving {x['saving_cells']:.2f} sel MSE {x['sel_mse_median']:.2e} contiguous {x['contiguous']}")
        print("  rule B: " + " | ".join(f"{r['tau']}:{r['reuse_steps'] or '-'}" for r in rows if r["rule"] == "B")[:2000])


if __name__ == "__main__":
    main()
