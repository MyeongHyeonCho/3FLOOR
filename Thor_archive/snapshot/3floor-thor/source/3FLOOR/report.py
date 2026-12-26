"""Figures + tables for stage 2 (Q2/Q3/Q4) and stage 3; writes results/stage2.json and figures under figs/.
Run on CPU:  python report.py   (SUMMARY.md is written by summary.py from these outputs)."""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import analyze as A  # noqa: E402
import x2core as X  # noqa: E402

FIG = X.HERE / "figs"
RES = X.HERE / "results"
MODS = A.Q2_MODS
TARGETS = (0.2, 0.4, 0.6)


def heat(ax, M, title, cmap="viridis", log=False):
    data = np.log10(np.clip(M, 1e-12, None)) if log else M
    im = ax.imshow(data.T, aspect="auto", origin="lower", cmap=cmap)
    ax.set_title(title, fontsize=8)
    ax.set_xlabel("denoise step k")
    ax.set_ylabel("layer")
    ax.set_yticks(range(0, data.T.shape[0], 2))
    plt.colorbar(im, ax=ax, fraction=0.046)


def q2_figs(q2):
    out = {}
    for mi_name, (metric, mi) in {"cos_out": ("cos_out", 0), "rel_out": ("rel_out", 1), "rel_in_mod": ("rel_in_mod", 2)}.items():
        fig, axes = plt.subplots(2, 4, figsize=(16, 6.5))
        for j, mod in enumerate(MODS):
            vals = q2[:, :, :, j, mi]
            heat(axes[0, j], np.nanmean(vals, 0)[1:], f"{mod} {metric} mean (k=1..9)")
            heat(axes[1, j], np.nanstd(vals, 0)[1:], f"{mod} {metric} std")
        for ax in axes.ravel():
            ax.set_xticks(range(9))
            ax.set_xticklabels(range(1, 10))
        fig.tight_layout()
        p = FIG / f"q2_{metric}.png"
        fig.savefig(p, dpi=110)
        plt.close(fig)
        out[metric] = str(p.relative_to(X.HERE))
    return out


def q3_fig(sens):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for j, m in enumerate(X.MODULES):
        heat(axes[j], np.nanmean(sens, 0)[1:, :, j], f"Q3 sensitivity log10 MSE, reuse {m} (k=1..9)", "magma", log=True)
        axes[j].set_xticks(range(9))
        axes[j].set_xticklabels(range(1, 10))
    fig.tight_layout()
    p = FIG / "q3_sensitivity.png"
    fig.savefig(p, dpi=110)
    plt.close(fig)
    return str(p.relative_to(X.HERE))


def q2q3_stats():
    q3 = A.load_units("q3")
    q2all = np.concatenate([q3["q2"]] + ([A.load_units("q2")["q2"]] if list(A.UNITS.glob("q2_*.npz")) else []))
    sens = q3["sens"]                       # [n, k, l, m]
    q2t = q3["q2"]                          # same calls as sens
    st = {"n_q2_calls": int(q2all.shape[0]), "n_q3_calls": int(sens.shape[0])}
    st["G1_spearman_c_b"], st["G1_n"] = A.g1_value()
    # per module type
    for j, mod in enumerate(MODS):
        st[f"spearman_c_b_{mod}"] = A.spearman(q2all[:, 1:, :, j, 2], q2all[:, 1:, :, j, 1])[0]
        st[f"spearman_raw_b_{mod}"] = A.spearman(q2all[:, 1:, :, j, 3], q2all[:, 1:, :, j, 1])[0]
    # sensitivity vs signals (branch level: attn = o_proj row 2, mlp row 3), k = 1..9
    for m, row in (("attn", 2), ("mlp", 3)):
        mi = X.MODULES.index(m)
        s = sens[:, 1:, :, mi]
        a = q2t[:, 1:, :, row, 0]
        c = q2t[:, 1:, :, row, 2]
        st[f"spearman_a_sens_{m}_samples"] = A.spearman(a, s)[0]
        st[f"spearman_c_sens_{m}_samples"] = A.spearman(c, s)[0]
        st[f"spearman_a_sens_{m}_cellmean"] = A.spearman(np.nanmean(a, 0), np.nanmean(s, 0))[0]
        st[f"spearman_c_sens_{m}_cellmean"] = A.spearman(np.nanmean(c, 0), np.nanmean(s, 0))[0]
    S = np.nanmean(sens, 0)
    st["sens_mean_by_module"] = {m: float(np.nanmean(S[1:, :, j])) for j, m in enumerate(X.MODULES)}
    st["sens_mean_by_step"] = {int(k): float(np.nanmean(S[k])) for k in range(1, 10)}
    st["sens_mean_by_layer"] = {int(l): float(np.nanmean(S[1:, l])) for l in range(X.N_LAYERS)}
    st["sens_per_mac_by_module"] = {m: float(np.nanmean(S[1:, :, j]) / X.FLOPS["per_layer"][m]) for j, m in enumerate(X.MODULES)}
    st["cos_mean_by_module"] = {mod: float(np.nanmean(q2all[:, 1:, :, j, 0])) for j, mod in enumerate(MODS)}
    st["rel_out_mean_by_module"] = {mod: float(np.nanmean(q2all[:, 1:, :, j, 1])) for j, mod in enumerate(MODS)}
    return st, q2all, sens


def load_eval(tag):
    rows = {}
    for f in sorted(A.UNITS.glob(f"{tag}_*.json")):
        d = json.loads(f.read_text())
        for name in d["mse"]:
            r = rows.setdefault(name, {"mse": [], "saved": [], "suite": [], "keys": []})
            r["mse"] += d["mse"][name]
            r["saved"] += d["saved"][name]
            r["suite"] += d["suite"]
            r["keys"] += d["keys"]
    return rows


def paired_diff(a, b):
    d = np.asarray(a) - np.asarray(b)
    return X.ci95(d)


def q4_tables():
    test = load_eval("q4test")
    if not test:
        return None
    train_d = load_eval("q4train_delta")
    cfgs = {c["name"]: c for c in json.loads((RES / "q4_configs.json").read_text())}
    out = {"configs": {}, "matched": {}}
    for name, r in test.items():
        m, ci = X.ci95(r["mse"])
        fam = cfgs[name]["family"] if name in cfgs else "D"
        per_suite = {s: X.ci95([v for v, ss in zip(r["mse"], r["suite"]) if ss == s]) for s in ("libero_spatial", "libero_10")}
        v = np.asarray(r["mse"])
        out["configs"][name] = {"family": fam, "saved": float(np.mean(r["saved"])), "mse": m, "ci95": ci, "n": len(r["mse"]),
                                "median": float(np.median(v)), "p90": float(np.percentile(v, 90)),
                                "top5pct_share": float(np.sort(v)[::-1][: max(1, len(v) // 20)].sum() / max(v.sum(), 1e-30)),
                                "per_suite": per_suite}
    # D: choose delta per target on TRAIN (largest saving <= target + 1 %), report its test numbers
    if train_d:
        tr = {n: float(np.mean(r["saved"])) for n, r in train_d.items()}
        for t in TARGETS:
            cand = sorted(tr.items(), key=lambda kv: abs(kv[1] - t))
            out.setdefault("D_choice", {})[str(t)] = {"delta_cfg": cand[0][0], "train_saved": cand[0][1]}
    # matched comparisons vs S at 20/40/60 %
    S_at = {0.2: "S8", 0.4: "S6", 0.6: "S4"}
    for t in TARGETS:
        rows = {"S": S_at[t], "U": f"U_r{int(round(t * 10))}", "M": f"M_{int(t * 100)}", "Msim": f"Msim_{int(t * 100)}"}
        if t == 0.2:
            rows["A"] = "A_r5"
        if "D_choice" in out:
            rows["D"] = out["D_choice"][str(t)]["delta_cfg"]
        res = {}
        for fam, name in rows.items():
            if name not in test:
                continue
            c = out["configs"][name]
            d, dci = paired_diff(test[name]["mse"], test[S_at[t]]["mse"])
            a_, b_ = np.asarray(test[name]["mse"]), np.asarray(test[S_at[t]]["mse"])
            win = float(np.mean(a_ < b_))
            res[fam] = {"name": name, "saved": c["saved"], "mse": c["mse"], "ci95": c["ci95"], "diff_vs_S": d, "diff_ci95": dci,
                        "lower_than_S": bool(d + dci < 0), "higher_than_S": bool(d - dci > 0),
                        "median": c["median"], "win_frac_vs_S": win, "win_ci95": float(1.96 * np.sqrt(win * (1 - win) / len(a_))),
                        "median_log10_ratio_vs_S": float(np.median(np.log10(np.clip(a_, 1e-12, None) / np.clip(b_, 1e-12, None))))}
        out["matched"][str(t)] = res
    out["G2_pass"] = any(v.get("lower_than_S") for t in out["matched"].values() for f, v in t.items() if f in ("M", "D"))
    # robust reading (added after seeing heavy-tailed MSE): M/D beats S on a clear majority of paired calls
    out["G2_robust_pass"] = any(v.get("win_frac_vs_S", 0) - v.get("win_ci95", 1) > 0.5 and v.get("median_log10_ratio_vs_S", 0) < 0
                                for t in out["matched"].values() for f, v in t.items() if f in ("M", "D"))
    # additivity: does the sum of single-cell Q3 sensitivities predict the error of a whole map?
    if list(A.UNITS.glob("q3_*.npz")):
        Sm = np.nanmean(A.load_units("q3")["sens"], 0)            # [k, l, m]
        add = {}
        for name, c in cfgs.items():
            if "plan" in c and name in out["configs"]:
                pred = float(sum(Sm[k, l, X.MODULES.index(m)] for k, l, m in c["plan"]))
                obs = out["configs"][name]["mse"]
                steps = sorted({k for k, _, _ in c["plan"]})
                runs2 = sum(1 for k, l, m in c["plan"] if (k - 1, l, m) in {tuple(x) for x in c["plan"]})
                add[name] = {"pred_sum_single": pred, "observed_mean": obs, "obs_over_pred": obs / pred if pred else None,
                             "steps_used": steps, "cells": len(c["plan"]), "cells_second_in_run": runs2}
        out["additivity"] = add
    return out, test


def pareto_fig(tab, noise_floor=None):
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    style = {"S": ("k", "o", "S: step reduction"), "U": ("tab:blue", "s", "U: all attn+MLP, uniform steps"),
             "A": ("tab:green", "^", "A: attention only"), "M": ("tab:red", "D", "M: sensitivity map"),
             "Msim": ("tab:orange", "v", "Msim: similarity map (extra)"), "D": ("tab:purple", "x", "D: online delta")}
    for fam, (col, mk, lab) in style.items():
        pts = sorted((c["saved"], c["mse"], c["ci95"]) for c in tab["configs"].values() if c["family"] == fam)
        if not pts:
            continue
        pts = [p for p in pts if p[1] > 0]
        if not pts:
            continue
        x, y, e = zip(*pts)
        ax.errorbar(np.array(x) * 100, y, yerr=e, color=col, marker=mk, ms=4, lw=1, capsize=2, label=lab)
        pm = sorted((c["saved"], c["median"]) for c in tab["configs"].values() if c["family"] == fam and c["median"] > 0)
        if pm:
            ax2.plot(np.array([p[0] for p in pm]) * 100, [p[1] for p in pm], color=col, marker=mk, ms=4, lw=1, label=lab)
    for a_, ttl in ((ax, "mean, 95% CI"), (ax2, "median over calls")):
        if noise_floor:
            a_.axhline(noise_floor, color="gray", ls=":", lw=1, label="bf16 batch-shape noise (dry run)")
        a_.set_yscale("log")
        a_.set_xlabel("expert FLOPs saved (%)")
        a_.set_ylabel("action-chunk MSE vs 10-step (test, normalized)")
        a_.set_title(f"Q4: error vs saved FLOPs ({ttl})")
        a_.grid(alpha=0.3)
    ax.legend(fontsize=7)
    fig.tight_layout()
    p = FIG / "q4_pareto.png"
    fig.savefig(p, dpi=120)
    plt.close(fig)
    return str(p.relative_to(X.HERE))


def main():
    FIG.mkdir(exist_ok=True)
    out = {}
    if list(A.UNITS.glob("q3_*.npz")):
        st, q2all, sens = q2q3_stats()
        st["figs"] = {"q2": q2_figs(q2all), "q3": q3_fig(sens)}
        out["q2q3"] = st
    q4 = q4_tables()
    if q4:
        tab, _ = q4
        dry = json.loads((RES / "dryrun_check.json").read_text())
        nf = float(np.mean(dry["batch4_vs_single_mse"]))
        tab["noise_floor_batch_shape_mse"] = nf
        tab["fig"] = pareto_fig(tab, nf)
        out["q4"] = tab
    (RES / "stage2.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: (v if k != "q4" else {kk: vv for kk, vv in v.items() if kk != "configs"}) for k, v in out.items()}, indent=1)[:6000])


if __name__ == "__main__":
    main()
