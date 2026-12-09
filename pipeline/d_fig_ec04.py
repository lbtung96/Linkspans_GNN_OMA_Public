"""EC-04 edge-input ablation with matched seeds (figure stage; tables are read, nothing is trained or scored).

d_figures.fig_ec04 draws the 802-d arm from t25_sweep_N600 (8 seeds, 123-130) next to three arms with 3 seeds (123-125): an
unmatched comparison. This stage uses seeds 123-125 for EVERY arm, at N = --n (1000 by default; the full arm is t25_sweep_N<n>).

Inputs (read only): results/T25_downstream/score/<test set>/summary.csv (one row per run x ckpt; the per-seed values),
results/T25_downstream/decomp/summary.csv (real bridges: frame "SSI, sensor nodes", column zeroshot_hybrid, n = 9).
Outputs, in <results>/figures (T24_unseen_in) or <results>/figures_paper_varexc (paper_varexc):
    fig_ec04_edge_inputs_N<n>.png / .pdf, ec04_matched_N<n>.csv

Bars = mean over the three seeds, dots = each seed (a failed seed is visible), error bars = SD over the seeds (ddof = 1;
the existing fig_ec04 draws the 95 % bootstrap over test structures instead, which says nothing about the seed spread).

    python tools/run_stage.py pipeline/d_fig_ec04.py --test-set T24_unseen_in --n 1000
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import d_common as D  # noqa: E402
import d_figstyle as F  # noqa: E402

plt = F.plt
M = F.MODE_NAMES
SEEDS = (123, 124, 125)
COLS = ["#2a78d6", "#eb6834", "#1baf7a", "#4a3aa7"]          # as fig_ec04
FRAME = "SSI, sensor nodes"


def arms_of(n: int) -> dict[str, tuple[str, str]]:
    """label -> (group, arm key in the decomp table = the same group name)."""
    g = {"full (802-d)": f"t25_sweep_N{n}", "real + orient. (402-d)": f"t25_ec04_real_orient_N{n}",
         "magnitude + orient. (402-d)": f"t25_ec04_mag_orient_N{n}", "orientation (2-d)": f"t25_ec04_orient_N{n}"}
    return {k: (v, v) for k, v in g.items()}


def sd(v) -> float:
    return float(np.std(v, ddof=1)) if len(v) > 1 else 0.0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-set", default="T24_unseen_in")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--ckpt", default="best_model")
    ap.add_argument("--fig-dir", type=Path, default=None, help="default: <results>/figures, or figures_paper_varexc for paper_varexc")
    a = ap.parse_args()
    R = D.results_root()
    out = (D.REPO / a.fig_dir if a.fig_dir and not a.fig_dir.is_absolute() else a.fig_dir) or \
        R / ("figures_paper_varexc" if a.test_set == "paper_varexc" else "figures")
    out.mkdir(parents=True, exist_ok=True)

    summ = [r for r in D.read_csv(R / "score" / a.test_set / "summary.csv") if r["ckpt"] == a.ckpt]
    dec = [r for r in D.read_csv(R / "decomp" / "summary.csv") if r["frame"] == FRAME]
    arms = arms_of(a.n)
    per: dict[str, dict] = {}
    for lab, (g, _) in arms.items():
        rows = {int(r["seed"]): r for r in summ if r["group"] == g and int(r["seed"]) in SEEDS}
        drows = {int(r["seed"]): r for r in dec if r["net"] == f"{g}_s{r['seed']}" and int(r["seed"]) in SEEDS}
        miss = [s for s in SEEDS if s not in rows or s not in drows]
        if miss:
            raise SystemExit(f"{lab} ({g}): missing seeds {miss} in score/{a.test_set}/summary.csv or decomp/summary.csv")
        d = {"group": g, "mac": {m: [float(rows[s][f"mac_{m}"]) for s in SEEDS] for m in M},
             "mac_mean": [float(rows[s]["mac_mean"]) for s in SEEDS], "freq": [float(rows[s]["freq_mae_hz"]) for s in SEEDS],
             "real": [float(drows[s]["zeroshot_hybrid"]) for s in SEEDS]}
        per[lab] = d

    # ---- table
    cols = ["arm", "group", "n_test_structures", "test_set", "n_train", "seeds"]
    for k in [f"mac_{m}" for m in M] + ["mac_mean", "freq_mae_hz", "real_zeroshot_hybrid_mac"]:
        cols += [f"{k}_mean", f"{k}_sd"] + [f"{k}_s{s}" for s in SEEDS]
    trows = []
    for lab, d in per.items():
        vals = {f"mac_{m}": d["mac"][m] for m in M}
        vals.update({"mac_mean": d["mac_mean"], "freq_mae_hz": d["freq"], "real_zeroshot_hybrid_mac": d["real"]})
        r = {"arm": lab, "group": d["group"], "n_test_structures": 500, "test_set": a.test_set, "n_train": a.n,
             "seeds": "-".join(map(str, SEEDS))}
        for k, v in vals.items():
            r[f"{k}_mean"] = f"{np.mean(v):.6f}"; r[f"{k}_sd"] = f"{sd(v):.6f}"
            for s, x in zip(SEEDS, v):
                r[f"{k}_s{s}"] = f"{x:.6f}"
        trows.append(r)
    csv_path = out / f"ec04_matched_N{a.n}.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(trows)
    print(f"  wrote {csv_path}", flush=True)

    # ---- figure
    rng = np.random.default_rng(F.JITTER_SEED)
    k = len(per)
    w = 0.8 / k
    with F.default_style(), plt.style.context("default"):
        fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(13.0, 3.9), constrained_layout=True)
        for i, (lab, d) in enumerate(per.items()):
            c = COLS[i % 4]
            x = np.arange(len(M)) + (i - (k - 1) / 2) * w
            mu = np.array([np.mean(d["mac"][m]) for m in M]); s_ = np.array([sd(d["mac"][m]) for m in M])
            a1.bar(x, mu, w * 0.92, color=c, label=lab, yerr=s_, capsize=1.5, ecolor="black", alpha=0.85)
            for xi, m in zip(x, M):
                v = d["mac"][m]
                a1.scatter(xi + rng.uniform(-w * 0.25, w * 0.25, len(v)), v, s=9, color="white", edgecolor="black", linewidths=0.6, zorder=5)
            for ax, v in ((a2, d["freq"]), (a3, d["real"])):
                ax.bar([i], [np.mean(v)], 0.7, color=c, yerr=[sd(v)], capsize=2, ecolor="black", alpha=0.85)
                ax.scatter(i + rng.uniform(-0.18, 0.18, len(v)), v, s=14, color="white", edgecolor="black", linewidths=0.7, zorder=5)
        a1.set_xticks(range(len(M))); a1.set_xticklabels(M); a1.set_ylim(0, 1.0); a1.set_ylabel("MAC vs FE target")
        a1.set_title("(a) Mode shapes", loc="left", fontsize=10); a1.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2, frameon=False)
        labs = list(per)
        for ax, yl, t in ((a2, "frequency MAE (Hz)", "(b) Frequencies"),
                          (a3, "mean MAC vs SSI (zero-shot)", "(c) Real bridges (n = 9): measured sensors + propagation")):
            ax.set_xticks(range(k)); ax.set_xticklabels(labs, rotation=20, fontsize=8); ax.set_ylabel(yl, fontsize=8)
            ax.set_title(t, loc="left", fontsize=10)
        a3.set_ylim(0, 1.0)
        fig.suptitle(f"EC-04 edge inputs, N = {a.n}, matched seeds {SEEDS[0]}-{SEEDS[-1]}, test set {a.test_set}, best_model "
                     f"(bars: seed mean; dots: seeds; error bars: SD over seeds)", fontsize=9)
        F.save(fig, out, f"fig_ec04_edge_inputs_N{a.n}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
