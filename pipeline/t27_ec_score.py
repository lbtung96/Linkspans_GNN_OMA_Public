"""Score the network on derived modal and support-parameter sets."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

for _thread_var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_thread_var] = "1"

import numpy as np

import t27_ec_common as C
import d_common as D
import d_score as DS

MODES = ("B1", "T1", "B2", "T2")
GATE_TOL = {"edge_attr_cpsd_full": 1e-4}
GATE_TOL_DEFAULT = 1e-5

def level_files(study: str, level: str, mock: bool) -> list[Path]:
    if level == "baseline":
        return C.files(mock=mock)
    folder = C.ROOT / "data" / (f"T27_{study}_mock" if mock else f"T27_{study}") / level / "samples"
    return sorted(folder.glob("*.npz"))


def net_rows(files: list[Path], run: str) -> list[dict]:
    original = D.test_files
    D.test_files = lambda *args, **kwargs: files
    try:
        return DS.score_task((run, "ec_derived", ("best_model",), "v2", None, None, False))["rows"]
    finally:
        D.test_files = original


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--study", choices=("ec17", "ec36"), required=True)
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--nets", nargs="+", default=None)
    ap.add_argument("--skip-fdd", action="store_true")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    levels = ("baseline", "m30", "mN100") if a.study == "ec17" else ("baseline", "kz050", "kz067", "kz080", "kz125", "kz150", "kz200", "kx050", "kx200")
    networks = a.nets or [f"t27_main_N2000_s{s}" for s in (123, 124, 125)]
    if a.mock and a.nets is None:
        networks = ["t26_nsweep_gat_orient_N2000_s126"]
    out = C.ROOT / "results/T27_downstream_orient" / ("ec17_truncation" if a.study == "ec17" else "ec36_support") / ("_mock" if a.mock else "")
    out.mkdir(parents=True, exist_ok=True)
    D.set_mock(False)
    import torch
    torch.set_num_threads(2)
    net = []
    t0 = time.perf_counter()
    for level in levels:
        files = level_files(a.study, level, a.mock)
        if not files:
            raise RuntimeError(f"no samples for {level}")
        for run in networks:
            rows = net_rows(files, run)
            for r in rows:
                r["study"], r["level"], r["idx"] = a.study, level, C.index(Path(r["sample"]))
            net += rows
            print(f"{level} {run}: network {len(rows)}", flush=True)
    D.write_csv(out / "network_rows.csv.gz", net)
    summary = []
    for level in levels:
        for run in networks:
            rr = [r for r in net if r["level"] == level and r["run"] == run]
            summary.append({"level": level, "method": run, "n": len(rr), "mac": float(np.mean([r["mac_mean"] for r in rr])),
                            "freq_mae_hz": float(np.mean([r["freq_mae_hz"] for r in rr])),
                            "torsion_identified": sum(r["mac_T1"] >= .8 and r["mac_T2"] >= .8 for r in rr)})
    D.write_csv(out / "summary.csv", summary)
    (out / "score_meta.json").write_text(json.dumps({"study": a.study, "mock": a.mock, "nets": networks,
        "seconds": time.perf_counter() - t0, "n_network_rows": len(net), "n_fdd_rows": 0,
        "record_gate_tol": {**GATE_TOL, "default": GATE_TOL_DEFAULT}, "record_gate": {}}, indent=2),
        encoding="utf-8")
    print(f"scored {a.study}, {len(net)} network rows", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
