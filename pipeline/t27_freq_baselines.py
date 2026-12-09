"""EC-25 record-free frequency baselines for T27, fitted on the v2 main training split."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import c_freq_baselines as B
import d_common as D
import label_sets as LS
from generate_population_dataset_modes4 import _parse_params_json


def load(files: list[Path]) -> dict:
    X, F, ng, names = [], [], [], []
    for f in files:
        with np.load(f, allow_pickle=True) as d:
            p = _parse_params_json(d)
            payload = LS.override_payload({k: d[k] for k in ("Ng", "params_json", "reference_file", "matched_mode_indices", "y_freq_hz")}, "v2")
            F.append(np.asarray(payload["y_freq_hz"], dtype=np.float64).reshape(-1))
        x, fn = B.features(p)
        X.append(x)
        ng.append(int(p["Ng"]))
        names.append(f.name)
    return {"X": np.array(X), "F": np.array(F), "ng": np.array(ng), "names": names, "feat_names": fn}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mock", action="store_true", help="evaluate the first structure per Ng in each set")
    a = ap.parse_args()
    train = [D.POOL2000 / n for n in (D.SPLITS_V2 / "N2000_train.txt").read_text(encoding="utf-8").split()]
    val = [D.POOL2000 / n for n in (D.SPLITS_V2 / "N2000_val.txt").read_text(encoding="utf-8").split()]
    sets = {"val": val}
    for name in ("T24_unseen_in", "T24_unseen_out"):
        sets[name] = sorted(D.test_sets()[name].dir.glob("*.npz"))
    tr = load(train)
    assert len(tr["names"]) == 1700
    print(f"fitted on {len(tr['names'])} v2 training structures")
    per, summary = [], []
    for set_name, files in sets.items():
        if a.mock:
            chosen = set()
            small = []
            for f in files:
                with np.load(f, allow_pickle=True) as d:
                    g = int(d["Ng"])
                if g not in chosen:
                    chosen.add(g); small.append(f)
            files = small
        te = load(files)
        pred = {"mean": np.tile(tr["F"].mean(0), (len(files), 1)),
                "ng_mean": np.array([tr["F"][tr["ng"] == g].mean(0) for g in te["ng"]]),
                "geom_knn": B.predict(tr, te, []),
                "geom_knn_noEr": B.predict(tr, te, ["E", "rho"])}
        for method, p in pred.items():
            err = np.abs(p - te["F"])
            for i, name in enumerate(te["names"]):
                per.append({"test_set": set_name, "method": method, "sample": name, "Ng": int(te["ng"][i]),
                            **{f"abs_err_{m}_hz": float(err[i, k]) for k, m in enumerate(B.M)},
                            "mae_hz": float(err[i].mean())})
            row = {"test_set": set_name, "method": method, "Ng": "all", "n": len(files),
                   **{f"mae_{m}_hz": float(err[:, k].mean()) for k, m in enumerate(B.M)},
                   "mae_hz": float(err.mean()), "rel_err_pct_mean": float((err / te["F"]).mean() * 100)}
            row["mae_hz_ci95_lo"], row["mae_hz_ci95_hi"] = D.strat_boot(err.mean(1), te["ng"])
            summary.append(row)
            for g in D.C.NG_VALUES:
                sub = err[te["ng"] == g]
                if len(sub):
                    summary.append({"test_set": set_name, "method": method, "Ng": g, "n": len(sub),
                                    **{f"mae_{m}_hz": float(sub[:, k].mean()) for k, m in enumerate(B.M)},
                                    "mae_hz": float(sub.mean()),
                                    "rel_err_pct_mean": float((sub / te["F"][te["ng"] == g]).mean() * 100)})
        print(set_name, ", ".join(f"{r['method']} {r['mae_hz']:.3f}" for r in summary if r["test_set"] == set_name and r["Ng"] == "all"))
    out = D.T27_RESULTS / ("_mock" if a.mock else "") / "freq_baselines"
    D.write_csv(out / "freq_baselines_per_sample.csv", per)
    D.write_csv(out / "freq_baselines.csv", summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
