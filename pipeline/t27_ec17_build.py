"""EC-17: baseline gate and 30 / below-100-Hz modal superposition.

Run via tools/run_stage.py. --gate uses 20 decks; --mock builds eight decks;
--run builds all 500. No source files are changed.
"""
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

LEVELS = ("m15", "m30", "mN100")


def one(path: Path, root: Path | None, gate: bool) -> dict:
    t0 = time.perf_counter()
    old = C.load(path)
    sampled = C.params(old)
    big = C.solve(sampled, 200)
    small = C.solve(sampled, 15)
    graph = C.build_projected_graph_from_model(big.model, include_sensor_map=False)
    if not np.array_equal(graph["graph_node_ids"], old["graph_node_ids"]) or not np.array_equal(graph["edge_index"], old["edge_index"]):
        raise RuntimeError(f"re-solved graph differs: {path.name}")
    idx = C.index(path)
    sel = np.asarray(old["matched_mode_indices"], int)
    f0 = np.asarray(old["matched_freq_hz"], float)
    freq_rel = float(np.max(np.abs(big.freq_all_hz[:15] - small.freq_all_hz) / np.maximum(1, small.freq_all_hz)))
    if freq_rel > 1e-8:
        raise RuntimeError(f"first 15 frequency gate failed: {path.name}: {freq_rel}")
    dots = np.sum(big.phi_u3_rep[:, sel] * small.phi_u3_rep[:, sel], axis=0)
    norm = np.linalg.norm(big.phi_u3_rep[:, sel], axis=0) * np.linalg.norm(small.phi_u3_rep[:, sel], axis=0)
    mac = (dots / norm) ** 2
    if float(np.min(mac)) < 1 - 1e-8:
        raise RuntimeError(f"matched mode MAC gate failed: {path.name}: {mac}")
    if np.max(np.abs(small.freq_all_hz[sel] - f0)) > 1e-5:
        raise RuntimeError(f"stored matched frequencies changed: {path.name}")
    n100 = int(np.searchsorted(big.freq_all_hz, 100, side="left"))
    if n100 < 30 or n100 == len(big.freq_all_hz):
        raise RuntimeError(f"200 modes did not bracket 100 Hz: {path.name}, n100={n100}")
    record = None
    rows = []
    for level, n in (("m15", 15), ("m30", 30), ("mN100", n100)):
        t1 = time.perf_counter()
        sr = C.gen.SolveResult(big.freq_all_hz[:n], big.phi_full[:, :n], big.phi_u3_rep[:, :n],
                               big.phi_u2_rep[:, :n], big.phi_rz_rep[:, :n], big.sensor_node_ids,
                               big.model, big.M_full, big.participation)
        feat, ag, _ = C.excitation_features(sr, sel, idx)
        if record is None:
            record = ag
        elif not np.array_equal(record, ag):
            raise RuntimeError(f"record changed across levels: {path.name}")
        err = C.record_error(feat, old) if level == "m15" else None
        if err and err["max"] > 1e-5:
            raise RuntimeError(f"m15 record gate failed: {path.name}: {err}")
        if root is not None and level != "m15":
            payload = dict(old)
            payload.update(feat)
            payload["t27_ec17_level"] = np.asarray(level)
            payload["t27_ec17_n_modes"] = np.asarray(n)
            target = root / level / "samples" / path.name
            if not target.exists():
                C.write_sample(target, payload)
        rows.append({"sample": path.name, "idx": idx, "Ng": int(sampled["Ng"]), "level": level,
                     "n_modes": n, "seconds": time.perf_counter() - t1,
                     "record_max_error": err["max"] if err else None,
                     "record_errors": err,
                     "freq_rel_max": freq_rel, "mode_mac_min": float(np.min(mac))})
    return {"rows": rows, "seconds": time.perf_counter() - t0}


def main() -> int:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--gate", action="store_true")
    g.add_argument("--mock", action="store_true")
    g.add_argument("--run", action="store_true")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    root = C.ROOT / "data" / ("T27_ec17_mock" if a.mock else "T27_ec17") if not a.gate else None
    if a.run and any((root / level / "MANIFEST.tsv").exists() for level in ("m30", "mN100")):
        raise RuntimeError(f"EC-17 data already finalized at {root}")
    out = C.ROOT / "results/T27_downstream_orient/ec17_truncation" / ("_mock" if a.mock else "")
    out.mkdir(parents=True, exist_ok=True)
    selected = C.files(mock=a.mock)
    if a.gate:
        selected = selected[:20]
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        rr = list(pool.map(one, selected, [root] * len(selected), [a.gate] * len(selected)))
    rows = [row for r in rr for row in r["rows"]]
    C.gen.to_json(rows)  # verify that all values are serializable by the generator convention
    (out / ("gate.json" if a.gate else "build.json")).write_text(json.dumps({
        "n_decks": len(selected), "n_rows": len(rows), "max_baseline_error": max(r["record_max_error"] for r in rows if r["level"] == "m15"),
        "rows": rows}, indent=2), encoding="utf-8")
    if a.run:
        C.finalize_levels(root, ("m30", "mN100"), study="ec17")
    print(f"EC17 {len(selected)} decks, max baseline error {max(r['record_max_error'] for r in rows if r['level']=='m15'):.3g}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
