"""EC-36 support spring scaling with the T24 matcher and admission gate."""
from __future__ import annotations

import argparse
import contextlib
import copy
import io
import json
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path

for _thread_var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_thread_var] = "1"

import numpy as np

import t27_ec_common as C
import z_gen_unseen as Z

LEVELS = {"kz050": ("kz_kN_per_m", .5), "kz067": ("kz_kN_per_m", .67),
          "kz080": ("kz_kN_per_m", .8), "kz125": ("kz_kN_per_m", 1.25),
          "kz150": ("kz_kN_per_m", 1.5), "kz200": ("kz_kN_per_m", 2.),
          "kx050": ("kx_kN_per_m", .5), "kx200": ("kx_kN_per_m", 2.)}


def assemble(sampled: dict, sr, match, lib, idx: int) -> tuple[dict, np.ndarray]:
    gen, sim = C.gen, C.sim
    original = sim.simulate_white_noise_from_modal_model
    capture = {}

    def seeded(*args, **kwargs):
        if "seed" in kwargs:
            raise RuntimeError("generator unexpectedly passed seed")
        r = original(*args, seed=np.random.SeedSequence([C.BASE, idx]), **kwargs)
        capture["ag"] = np.asarray(r["ag_inputs"])
        return r

    if gen.simulate_white_noise_from_modal_model is not original:
        raise RuntimeError("generator simulator is not production simulator")
    gen.simulate_white_noise_from_modal_model = seeded
    try:
        sel = np.asarray(match.selected_idx, int)
        f4 = sr.freq_all_hz[sel]
        p4 = sr.phi_u3_rep[:, sel]
        payload = gen.assemble_phase1_sample_payload(
            sample_id=idx, sampled=sampled, solve_res=sr, match_res=match,
            matcher_config_json=json.dumps(asdict(gen.MODE_MATCH_CONFIG), sort_keys=True),
            reference_file=str(lib.source_file), freqs_4=f4, phi_u3_4=p4,
            S4=gen.compute_S(p4), bandpass=True)
    finally:
        gen.simulate_white_noise_from_modal_model = original
    return payload, capture["ag"]


def one(path: Path, root: Path | None, gate: bool = False) -> list[dict]:
    old = C.load(path)
    base = C.params(old)
    idx = C.index(path)
    rows = []
    ag0 = None
    levels = {"baseline": ("kz_kN_per_m", 1.)} if gate else {"baseline": ("kz_kN_per_m", 1.), **LEVELS}
    for level, (spring, factor) in levels.items():
        t0 = time.perf_counter()
        sampled = copy.deepcopy(base)
        sampled["spring"][spring] *= factor
        row = {"sample": path.name, "idx": idx, "Ng": int(base["Ng"]), "level": level,
               "spring": spring, "factor": factor, "inside_training_range":
               17500 <= sampled["spring"][spring] <= 22500 if spring.startswith("kz") else 1750 <= sampled["spring"][spring] <= 2250}
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                sr, match, lib = Z.solve_match(sampled)
            springs = np.asarray(sr.model["springs"], float)
            for dof, key, count in ((1, "kx_kN_per_m", int(sampled["Ng"])), (3, "kz_kN_per_m", 2)):
                values = springs[springs[:, 1] == dof, 2]
                if len(values) != count or not np.allclose(values, sampled["spring"][key], rtol=0, atol=1e-10):
                    raise RuntimeError(f"model springs differ from override: {path.name}, {level}, DOF {dof}")
            sel = np.asarray(match.selected_idx, int)
            cells = Z.Z.cell_test(sr.phi_u3_rep[:, sel], int(sampled["Ng"]))
            if not all(v["pass"] for v in cells.values()):
                raise ValueError("cell test failed: " + ",".join(k for k, v in cells.items() if not v["pass"]))
            payload, ag = assemble(sampled, sr, match, lib, idx)
            if ag0 is None:
                ag0 = ag
            elif not np.array_equal(ag0, ag):
                raise RuntimeError("record changed across levels")
            if level == "baseline":
                errors = C.record_error(payload, old)
                for k in ("matched_mode_indices", "edge_index", "graph_node_ids"):
                    if not np.array_equal(payload[k], old[k]):
                        raise RuntimeError(f"baseline {k} differs")
                if float(np.max(np.abs(payload["y_freq_hz"] - old["y_freq_hz"]))) > 1e-5:
                    raise RuntimeError("baseline frequencies differ")
                for j in range(4):
                    if np.dot(payload["y_mode_shape_signed"][:, j], old["y_mode_shape_signed"][:, j]) ** 2 / (
                            np.dot(payload["y_mode_shape_signed"][:, j], payload["y_mode_shape_signed"][:, j]) *
                            np.dot(old["y_mode_shape_signed"][:, j], old["y_mode_shape_signed"][:, j])) < 1 - 1e-8:
                        raise RuntimeError(f"baseline signed mode {j} differs beyond eigsh sign")
                if errors["max"] > 1e-5:
                    raise RuntimeError(f"baseline record differs: {errors}")
                row["record_max_error"] = errors["max"]
                row["record_errors"] = errors
            elif root is not None:
                payload["t27_ec36_level"] = np.asarray(level)
                payload["excitation_seed_base"] = np.asarray(C.BASE, np.int64)
                payload["excitation_seed_index"] = np.asarray(idx, np.int64)
                target = root / level / "samples" / path.name
                if not target.exists():
                    C.write_sample(target, payload)
            row.update(accepted=True, reason="", selected_idx=sel.tolist(),
                       freq_hz=np.asarray(sr.freq_all_hz[sel], float).tolist(),
                       selected_mac=np.asarray(match.selected_mac, float).tolist())
        except ValueError as exc:
            if level == "baseline":
                raise
            row.update(accepted=False, reason=str(exc)[:200])
        row["seconds"] = time.perf_counter() - t0
        rows.append(row)
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--gate", action="store_true")
    g.add_argument("--mock", action="store_true")
    g.add_argument("--run", action="store_true")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    selected = C.files(mock=a.mock)
    if a.gate:
        selected = selected[:20]
    root = C.ROOT / "data" / ("T27_ec36_mock" if a.mock else "T27_ec36") if not a.gate else None
    if a.run and any((root / level / "MANIFEST.tsv").exists() for level in LEVELS):
        raise RuntimeError(f"EC-36 data already finalized at {root}")
    out = C.ROOT / "results/T27_downstream_orient/ec36_support" / ("_mock" if a.mock else "")
    out.mkdir(parents=True, exist_ok=True)
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        rows = [r for rr in pool.map(one, selected, [root] * len(selected), [a.gate] * len(selected)) for r in rr]
    result = {"n_decks": len(selected), "max_baseline_error": max(r["record_max_error"] for r in rows if r["level"] == "baseline"),
              "rows": rows}
    (out / ("gate.json" if a.gate else "build.json")).write_text(json.dumps(result, indent=2), encoding="utf-8")
    if a.run:
        C.finalize_levels(root, tuple(LEVELS), study="ec36")
    print(f"EC36 {len(selected)} decks, max baseline error {result['max_baseline_error']:.3g}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
