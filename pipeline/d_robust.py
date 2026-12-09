"""T25 - robustness of the networks to excitation changes: inference only, on the T22 test sets.

    python tools/run_stage.py pipeline/d_robust.py --nets <runs> [--sets test_T30 test_noise_a020 ... paper_varexc_T120]
    python tools/run_stage.py pipeline/d_robust.py --group sweep --sets all           # every t25_sweep_N2000_* run, all 11
    python tools/run_stage.py pipeline/d_robust.py --mock

The T22 sets (data/T22/test_*, data/T13/paper_varexc_T120; results/T22_excitation_study/README.md) are the 500 paper test
structures under their own records, white 60 s unless stated: record length (test_T30 = 30 s, paper_varexc_T120 = 120 s),
support measurement noise (a020 / a050 / a100), colour (col1, col2, narrowband), spatial correlation (rho 0.5 / 0.9 / 1.0).
The reference condition is paper_varexc (white, 60 s, independent supports).  Scoring is d_score's (best checkpoint by default,
the three checkpoints on request) - one folder per set under results/T25_downstream/robust/<set>/ - plus

  robust_summary.csv   per group x checkpoint x set: seed-averaged MAC (mean and per mode) and frequency MAE, the
                       structure bootstrap of d_score (within Ng), the seed SD, and the PAIRED change against paper_varexc
                       (each structure averaged over the seeds, difference per structure, stratified bootstrap 95 %)
  robust_per_mode.csv  the same per mode (EC-05: which modes lose out)

The sealed T24 sets are not robustness sets and are refused here.  Node input (psd_mask networks: every node of a stored
test input is measured, flag 1) and the v2 label filter are d_score's.
T27 (2026-12-02): `--results T27` writes to results/T27_downstream_orient/robust[/<set>]; --group t27main | ... (T27 names);
--mock --results T27: the T27 mock main and mask networks.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import d_common as D  # noqa: E402
import d_score as S  # noqa: E402

ALL_SETS = ("test_T30", "paper_varexc_T120", "test_noise_a020", "test_noise_a050", "test_noise_a100", "test_col1",
            "test_col2", "test_nb", "test_rho05", "test_rho09", "test_rho10")
FACTOR = {"test_T30": "length", "paper_varexc_T120": "length", "test_noise_a020": "noise", "test_noise_a050": "noise",
          "test_noise_a100": "noise", "test_col1": "colour", "test_col2": "colour", "test_nb": "colour",
          "test_rho05": "correlation", "test_rho09": "correlation", "test_rho10": "correlation"}
REF = "paper_varexc"


def seed_avg(rows: list[dict], group: str, ck: str, col: str) -> dict[str, float]:
    g = [r for r in rows if r["group"] == group and r["ckpt"] == ck]
    seeds = sorted({r["seed"] for r in g}, key=lambda x: (x is None, x))
    tab = {(r["sample"], r["seed"]): float(r[col]) for r in g}
    return {s: float(np.mean([tab[(s, sd)] for sd in seeds if (s, sd) in tab])) for s in sorted({r["sample"] for r in g})}


def contrasts(per_set: dict[str, list[dict]]) -> tuple[list[dict], list[dict]]:
    out, per_mode = [], []
    ref = per_set[REF]
    cols = ["mac_mean", "freq_mae_hz"]
    for ts, rows in per_set.items():
        for grp, ck in sorted({(r["group"], r["ckpt"]) for r in rows}):
            seeds = sorted({r["seed"] for r in rows if r["group"] == grp and r["ckpt"] == ck}, key=lambda x: (x is None, x))
            row = {"group": grp, "ckpt": ck, "test_set": ts, "factor": FACTOR.get(ts, "reference" if ts == REF else ""),
                   "n_seeds": len(seeds)}
            for col in cols + [f"mac_{m}" for m in D.MODES]:
                x = seed_avg(rows, grp, ck, col)
                y = seed_avg(ref, grp, ck, col)
                common = sorted(set(x) & set(y))
                ng = np.array([D.sample_ng(s) for s in common])
                vx, vy = np.array([x[s] for s in common]), np.array([y[s] for s in common])
                lo, hi = D.strat_boot(vx, ng)
                dlo, dhi = D.strat_boot(vx - vy, ng)
                if col in cols:
                    row.update({col: float(vx.mean()), f"{col}_lo": lo, f"{col}_hi": hi, f"d_{col}": float((vx - vy).mean()),
                                f"d_{col}_lo": dlo, f"d_{col}_hi": dhi})
                else:
                    per_mode.append({"group": grp, "ckpt": ck, "test_set": ts, "factor": row["factor"], "metric": col,
                                     "value": float(vx.mean()), "lo": lo, "hi": hi, "d_vs_ref": float((vx - vy).mean()),
                                     "d_lo": dlo, "d_hi": dhi})
            sp = [float(np.mean([r[c] for r in rows if r["group"] == grp and r["ckpt"] == ck and r["seed"] == s]))
                  for s in seeds for c in ("mac_mean",)]
            row["mac_mean_seed_sd"] = D.sd(sp)
            row["n_structures"] = len(common)
            out.append(row)
    return out, per_mode


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--nets", nargs="+", default=None)
    ap.add_argument("--group", choices=["main", "sweep", "ec04", "mask", "maskflag", "mock", "t27main", "t27sweep", "t27mask", "t27mock"], default=None)
    ap.add_argument("--sets", nargs="+", default=["all"])
    ap.add_argument("--ckpts", nargs="+", default=["best_model"])
    ap.add_argument("--label-set", default="v2", choices=["orig", "v2"],
                    help="labels of the test structures (default v2; orig for archived stand-in networks)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--results", choices=["T25", "T27"], default="T25",
                    help="T27: write to results/T27_downstream_orient/robust (T27 networks)")
    a = ap.parse_args()
    D.set_mock(a.mock)
    if a.results == "T27":                                   # T27 (2026-12-02)
        D.use_t27_results()
        if a.mock and not a.nets:
            a.nets = S.t27_mock_nets(("t27main", "t27mask"))
    if a.mock:
        a.nets = a.nets or ["ec_t22_K1_cohorient_signinv_N600_s123", "ec_t22_K1_cohorient_signinv_N600_s124"]
        a.sets = ["test_nb", "test_noise_a050"] if a.sets == ["all"] else a.sets
        a.limit = a.limit or 8
    sets = list(ALL_SETS) if a.sets == ["all"] else a.sets
    if any(s.startswith("T24") for s in sets):
        raise SystemExit("the sealed T24 sets are scored by d_score, once, not by the robustness stage")
    nets = S.resolve_nets(a)
    t0 = time.time()
    per_set: dict[str, list[dict]] = {}
    for ts in [REF] + [s for s in sets if s != REF]:
        out = D.out_dir(f"robust/{ts}")
        per_set[ts] = S.run_and_write(nets, ts, out, tuple(a.ckpts), a.label_set, a.limit, a.workers, a.mock)
    rows, per_mode = contrasts(per_set)
    out = D.out_dir("robust")
    D.write_csv(out / "robust_summary.csv", rows)
    D.write_csv(out / "robust_per_mode.csv", per_mode)
    D.write_json(out / "meta.json", {"reference": REF, "sets": sets, "nets": nets, "ckpts": a.ckpts, "label_set": a.label_set,
                                     "contrast": "per structure: seed-averaged metric(set) - seed-averaged metric(paper_varexc); "
                                                 f"stratified (Ng) bootstrap of the mean, {D.BOOT_N} replicates, seed {D.BOOT_SEED}",
                                     "mock": a.mock, "wall_s": round(time.time() - t0, 1)})
    for r in rows:
        D.log(f"{r['group']:<38} {r['ckpt']:<12} {r['test_set']:<18} MAC {r['mac_mean']:.3f} ({r['d_mac_mean']:+.3f}) "
              f"f-MAE {r['freq_mae_hz']:.3f} ({r['d_freq_mae_hz']:+.3f})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
