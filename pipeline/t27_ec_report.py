"""Summarise EC mock/full scores as paired within-Ng level-minus-baseline contrasts."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys

import numpy as np
import pandas as pd

import t27_ec_common as C
import d_common as D


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--study", choices=("ec17", "ec36"), required=True)
    ap.add_argument("--mock", action="store_true")
    a = ap.parse_args()
    out = C.ROOT / "results/T27_downstream_orient" / ("ec17_truncation" if a.study == "ec17" else "ec36_support") / ("_mock" if a.mock else "")
    net = pd.read_csv(out / "network_rows.csv.gz")
    build = json.loads((out / "build.json").read_text(encoding="utf-8"))
    gates = pd.DataFrame(build["rows"])
    if a.study == "ec17":
        gates["accepted"] = True
        gates.loc[gates.level == "m15", "level"] = "baseline"
    gate_counts = gates.groupby(["level", "Ng", "accepted"], dropna=False).size().reset_index(name="n")
    gate_counts.to_csv(out / "gate_counts.csv", index=False)
    timing = []
    for level, group in gates.groupby("level"):
        sample_dir = C.ROOT / "data" / (f"T27_{a.study}_mock" if a.mock else f"T27_{a.study}") / level / "samples"
        bytes_now = sum(p.stat().st_size for p in sample_dir.glob("*.npz")) if sample_dir.is_dir() else 0
        timing.append({"level": level, "n_decks": len(group), "n_accepted": int(group.accepted.sum()),
                       "mean_worker_s": float(group.seconds.mean()), "sum_worker_s": float(group.seconds.sum()),
                       "full_500_s_6_workers": float(group.seconds.sum() * 500 / len(set(gates.idx)) / 6),
                       "mock_bytes": bytes_now, "full_bytes_est": int(bytes_now * 500 / len(set(gates.idx))) if a.mock else bytes_now})
    pd.DataFrame(timing).to_csv(out / "timing_estimate.csv", index=False)
    # One network mean per deck across the available seeds. Training-seed SD is reported separately.
    net["method"] = "network"
    net["freq_rel_mae"] = np.mean(np.column_stack([net[f"freq_abs_err_{m}_hz"] / net[f"freq_true_{m}_hz"] for m in D.MODES]), axis=1)
    cols = ["mac_mean", "freq_mae_hz", "freq_rel_mae"] + [f"mac_{m}" for m in D.MODES] + [f"freq_abs_err_{m}_hz" for m in D.MODES]
    navg = net.groupby(["level", "idx", "Ng"], as_index=False)[cols].mean()
    navg["method"] = "network"
    paired = []
    for table in (navg,):
        method = table.method.iloc[0]
        baseline = table[table.level == "baseline"].set_index("idx")
        for level in sorted(set(table.level) - {"baseline"}):
            current = table[table.level == level].set_index("idx")
            ix = sorted(set(current.index) & set(baseline.index))
            ng = current.loc[ix, "Ng"].to_numpy()
            for metric in ("mac_mean", "freq_mae_hz", "freq_rel_mae"):
                v = (current.loc[ix, metric] - baseline.loc[ix, metric]).to_numpy(float)
                lo, hi = D.strat_boot(v, ng)
                paired.append({"level": level, "method": method, "metric": metric, "n": len(ix),
                               "delta": float(np.mean(v)), "lo": lo, "hi": hi})
    pd.DataFrame(paired).to_csv(out / "paired.csv", index=False)
    modes = []
    for (level, run), group in net.groupby(["level", "run"]):
        for mode in D.MODES:
            modes.append({"level": level, "method": run, "mode": mode, "n": len(group),
                          "mac": float(group[f"mac_{mode}"].mean()),
                          "freq_mae_hz": float(group[f"freq_abs_err_{mode}_hz"].mean())})
    pd.DataFrame(modes).to_csv(out / "per_mode.csv", index=False)
    seed = []
    for (level, run), group in net.groupby(["level", "run"]):
        seed.append({"level": level, "run": run, "mac": group.mac_mean.mean(),
                     "freq_mae_hz": group.freq_mae_hz.mean(),
                     "torsion_identified_run": bool(group.mac_T1.mean() >= .8 and group.mac_T2.mean() >= .8)})
    seed_df = pd.DataFrame(seed)
    seed_df.to_csv(out / "seed_table.csv", index=False)
    seed_spread = []
    for level, group in seed_df.groupby("level"):
        seed_spread.append({"level": level, "n_runs": len(group), "mac_seed_sd": float(group.mac.std(ddof=1)) if len(group) > 1 else None,
                            "freq_mae_seed_sd_hz": float(group.freq_mae_hz.std(ddof=1)) if len(group) > 1 else None,
                            "torsion_runs_identified": int(group.torsion_identified_run.sum())})
    pd.DataFrame(seed_spread).to_csv(out / "seed_spread.csv", index=False)
    if a.study == "ec36":
        slopes = []
        baseline = net[net.level == "baseline"].set_index(["run", "idx"])
        for (level, run), group in net[net.level != "baseline"].groupby(["level", "run"]):
            joined = group.set_index(["run", "idx"]).join(baseline, rsuffix="_base", how="inner")
            for mode in D.MODES:
                x = joined[f"freq_true_{mode}_hz"] - joined[f"freq_true_{mode}_hz_base"]
                y = joined[f"freq_pred_{mode}_hz"] - joined[f"freq_pred_{mode}_hz_base"]
                slopes.append({"level": level, "run": run, "mode": mode, "n": len(joined),
                               "slope": float(np.dot(x, y) / np.dot(x, x)) if np.dot(x, x) else None})
        pd.DataFrame(slopes).to_csv(out / "frequency_shift_slope.csv", index=False)
    local_rows = []
    for name in ("network_rows.csv.gz",):
        path = out / name
        h = hashlib.sha256()
        with path.open("rb") as fh:
            for block in iter(lambda: fh.read(1 << 20), b""):
                h.update(block)
        local_rows.append(f"{name}\t{path.stat().st_size}\t{h.hexdigest()}")
    (out / "LOCAL_TABLES.tsv").write_text("path\tbytes\tsha256\n" + "\n".join(local_rows) + "\n", encoding="utf-8")
    print(f"{a.study}: {len(paired)} paired contrasts, {len(gate_counts)} gate counts")
    return 0


if __name__ == "__main__":
    sys.exit(main())
