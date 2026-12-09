"""T23 - relabel the Ng = 2 balcony structures against a corrected template (variant R1: full re-match).

    python tools/run_stage.py pipeline/z_relabel.py --template          # write ref_modes_Ng2_Balcony_v2.npz
    python tools/run_stage.py pipeline/z_relabel.py --run --workers 6   # re-solve + re-match, write data/labels_v2/
    python tools/run_stage.py pipeline/z_relabel.py --gates             # results/T23_relabel_ng2/ (gates, counts)

Cause.  ref_modes_Ng2_Balcony.npz picks template modes [2, 3, 4, 5] as B1, T1, B2, T2.  Template mode 4 (4.83 Hz)
is a torsion of the balcony tip, mode 5 (6.04 Hz) the span bending mode; the span torsion is mode 8 (9.65 Hz).
So every Ng = 2 balcony deck was matched to a template whose "B2" is a torsion and whose "T2" a bending mode.

Rule (R1).  ref_modes_Ng2_Balcony_v2.npz = the original with indices [2, 3, 5, 8] (and the four library fields
that are copies of the indexed columns).  Each affected structure is re-solved from its params_json (the
generator's build_solver_params / run_solver, 15 modes) and re-matched with the generator's own matcher and
config (match_target_modes, MODE_MATCH_CONFIG) against v2; the s0 gate (every selected MAC >= 0.85) must hold.
The label fields are then computed as the generator computes them (assemble_phase1_sample_payload:
phi_u3_all over every FE node, |.| normalised by column max -> y_mode_shape_abs; build_signed_mode_shape_payload
against the v2 template -> y_mode_shape_signed and the sign fields; compute_S), with one refinement: a slot
whose FE mode AND template mode are both unchanged keeps the stored column byte for byte (the re-solve
reproduces it to ~1e-7, checked by the gates), so only what the relabel changes differs from the stored file.

Label-only.  Every record was simulated from all 15 FE modes (use_all_modes=True), so x_psd, the 800-d coherency
and the orientation do not depend on the matched indices and are untouched.  The exception, documented and not
fixed: edge_attr_cpsd / edge_attr_cpsd_resonance (8-d, sampled at the matched frequencies) and their
*_matched_freq_hz fields, read only by the edge mode "cpsd_resonance", which no current network uses.

Sources relabelled: the 568 Ng = 2 balcony structures of the population (data/population) and the 51 of T5's
fresh_test (data/T5/fresh_test, its own parameter seed; fresh_test_paperexc holds the same structures).  The
stored sets are never written.  Output: data/labels_v2/<source>/<sample stem>.npz + index.csv, keyed by the
structure key z_common.params_key (SHA-256 of params_json), and MANIFEST.tsv (SHA-256 per file).
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")

import numpy as np  # noqa: E402

import z_common as Z  # noqa: E402

# label fields of a sample, by how they depend on the slot (columns = B1, T1, B2, T2)
COL2D = ("y_mode_shape_abs", "y_mode_shape_signed", "phi_u3_sensor_4", "phi_u3_sensor_4_signed",
         "phi_u3_sensor_4_signed_norm")
COL1D = ("y_mode_shape_scale", "y_mode_shape_signed_scale", "y_freq_hz", "matched_freq_hz", "matched_mode_indices",
         "selected_mode_indices_sensor_domain", "sign_flip_factors", "sign_reference_dot_before",
         "sign_reference_dot_after", "sign_reference_sensor_index", "sign_reference_sensor_node_id",
         "sign_fallback_used", "sign_ambiguous_flag", "sign_fallback_reason", "S4")
WHOLE = ("matched_mac", "matched_composite_score", "matched_ambiguity_flag", "matcher_result_json", "reference_file",
         "sign_alignment_ready", "sign_reference_template_sensor_4", "sign_rule_name", "sign_rule_description")
LABEL_FIELDS = COL2D + COL1D + WHOLE
# excitation-independent fields derived from the matched frequencies: stale under v2, documented, not rewritten
STALE_FEATURE_FIELDS = ("edge_attr_cpsd", "edge_attr_cpsd_resonance", "edge_attr_cpsd_matched_freq_hz",
                        "edge_attr_cpsd_sampled_freq_hz", "edge_attr_cpsd_bin_indices",
                        "edge_attr_cpsd_resonance_matched_freq_hz", "edge_attr_cpsd_resonance_sampled_freq_hz",
                        "edge_attr_cpsd_resonance_bin_indices")
TEMPLATE_INDEX_FIELDS = ("ref_mode_indices_0based", "Phi_u3_target_library", "Phi_u2_target_library",
                         "freq_hz_target_library", "library_mode_indices")


# ------------------------------------------------------------------------------------------------ template
def build_template_v2(write: bool = True) -> dict:
    """ref_modes_Ng2_Balcony_v2.npz from the original, same keys / order / dtypes, indices [2, 3, 5, 8].

    Fields that depend on the indices (each a copy of the indexed columns in the original, checked):
      ref_mode_indices_0based  (4,)       the template modes used as B1, T1, B2, T2
      Phi_u3_target_library    (40, 4, 1) Phi_u3_ref[:, idx]  (one library member per target)
      Phi_u2_target_library    (40, 4, 1) Phi_u2_ref[:, idx]
      freq_hz_target_library   (4, 1)     freq_hz_ref[idx]
      library_mode_indices     (4, 1)     idx
    Index-free (kept): Ng, Nx, L_mm, x_fracs, sensor_node_ids, sensor_xy, freq_hz_ref, Phi_u3_ref, Phi_u2_ref
    (the template's 20 solved modes), library_sample_ids [-1] (the template itself), Phi_sig_target_library
    (empty, (0, 4, 0): no signature library) and signature_meta_json ('': none)."""
    if Z.sha256_file(Z.TEMPLATE_ORIG) != Z.TEMPLATE_ORIG_SHA256:
        raise RuntimeError("ref_modes_Ng2_Balcony.npz changed")
    z = np.load(Z.TEMPLATE_ORIG, allow_pickle=False)
    old = np.asarray(z["ref_mode_indices_0based"])
    if old.tolist() != list(Z.ORIG_REF_IDX):
        raise RuntimeError(f"unexpected original indices {old.tolist()}")
    # the original's library fields are exactly the indexed columns: the same rule rebuilds them for v2
    assert np.array_equal(z["Phi_u3_target_library"][:, :, 0], z["Phi_u3_ref"][:, old])
    assert np.array_equal(z["Phi_u2_target_library"][:, :, 0], z["Phi_u2_ref"][:, old])
    assert np.array_equal(z["freq_hz_target_library"][:, 0], z["freq_hz_ref"][old])
    assert np.array_equal(z["library_mode_indices"][:, 0], old)
    assert z["Phi_sig_target_library"].size == 0 and str(z["signature_meta_json"]) == ""
    idx = np.asarray(Z.V2_REF_IDX, dtype=old.dtype)
    out = {}
    for k in z.files:
        v = z[k]
        if k == "ref_mode_indices_0based":
            v = idx.copy()
        elif k == "Phi_u3_target_library":
            v = np.ascontiguousarray(z["Phi_u3_ref"][:, idx][:, :, None]).astype(z[k].dtype)
        elif k == "Phi_u2_target_library":
            v = np.ascontiguousarray(z["Phi_u2_ref"][:, idx][:, :, None]).astype(z[k].dtype)
        elif k == "freq_hz_target_library":
            v = np.ascontiguousarray(z["freq_hz_ref"][idx][:, None]).astype(z[k].dtype)
        elif k == "library_mode_indices":
            v = idx[:, None].astype(z[k].dtype)
        assert v.dtype == z[k].dtype and v.shape == z[k].shape, k
        out[k] = v
    if write:
        if Z.TEMPLATE_V2.exists():
            have = np.load(Z.TEMPLATE_V2, allow_pickle=False)
            same = list(have.files) == list(out) and all(np.array_equal(have[k], out[k]) for k in out)
            if not same:
                raise RuntimeError(f"{Z.TEMPLATE_V2.name} exists and differs; delete it by hand to rebuild")
        else:
            np.savez(Z.TEMPLATE_V2, **out)
    ti, span = Z.mode_features(out["Phi_u3_ref"], int(out["Ng"]))
    ti0, span0 = Z.mode_features(z["Phi_u3_ref"], int(z["Ng"]))
    return {"orig_sha256": Z.sha256_file(Z.TEMPLATE_ORIG), "v2_sha256": Z.sha256_file(Z.TEMPLATE_V2)
            if Z.TEMPLATE_V2.exists() else None,
            "changed_fields": [k for k in out if not np.array_equal(out[k], z[k])],
            "template_modes": [{"mode": i, "freq_hz": float(z["freq_hz_ref"][i]), "ti": float(ti0[i]),
                                "span": float(span0[i])} for i in range(12)],
            "orig_cells": Z.cell_test(z["Phi_u3_ref"][:, old], 2),
            "v2_cells": Z.cell_test(out["Phi_u3_ref"][:, idx], 2)}


# ------------------------------------------------------------------------------------------------ relabel
def _libs():
    import generate_population_dataset_modes4 as gen
    from standalone_mode_matching_mmi import load_reference_mode_library
    return (load_reference_mode_library(Z.TEMPLATE_ORIG.name, target_names=gen.MODE_NAMES),
            load_reference_mode_library(Z.TEMPLATE_V2.name, target_names=gen.MODE_NAMES))


def label_payload(sr, idx: np.ndarray, graph_node_ids: np.ndarray, sampled: dict, reference_file: str) -> dict:
    """The generator's label fields for FE modes `idx` of the solution `sr` (assemble_phase1_sample_payload,
    without the simulation: phi_u3_all is the u3 row of every FE node, as simulate_white_noise_from_modal_model
    builds it for its labels)."""
    import generate_population_dataset_modes4 as gen
    import simulate_uniform_inertial_u3_white_noise as SIM
    from grid_modal_Kinematic_MPC import gdof0

    idx = np.asarray(idx, dtype=int).reshape(-1)
    nn = int(np.asarray(sr.model["nodes"]).shape[0])
    PhiN = np.asarray(sr.phi_full[:, idx], dtype=float)
    phi_u3_all = np.zeros((nn, idx.size), dtype=float)
    for nid in range(1, nn + 1):
        phi_u3_all[nid - 1, :] = PhiN[gdof0(nid, 3), :]
    abs_norm, abs_scale = SIM.normalize_cols_by_max_abs(np.abs(phi_u3_all))
    rows = np.asarray(graph_node_ids, dtype=np.int64) - 1
    phi4 = np.asarray(sr.phi_u3_rep[:, idx], dtype=float)
    sp = gen.build_signed_mode_shape_payload(sampled=sampled, solve_res=sr, reference_file=reference_file,
                                             phi_u3_sensor_4=phi4, phi_u3_full_4=phi_u3_all,
                                             graph_node_ids=graph_node_ids)
    freqs = np.asarray(sr.freq_all_hz[idx], dtype=float)
    out = {
        "y_mode_shape_abs": np.asarray(abs_norm, dtype=float)[rows, :],
        "y_mode_shape_scale": np.asarray(abs_scale, dtype=float).reshape(-1),
        "y_freq_hz": np.asarray(freqs, dtype=np.float32),
        "matched_mode_indices": idx.astype(np.int64),
        "matched_freq_hz": freqs,
        "selected_mode_indices_sensor_domain": idx.astype(np.int64),
        "phi_u3_sensor_4": phi4,
        "S4": np.asarray(gen.compute_S(phi4), dtype=float),
        "reference_file": np.asarray(str(reference_file)),
    }
    for k in ("y_mode_shape_signed", "y_mode_shape_signed_scale", "phi_u3_sensor_4_signed",
              "phi_u3_sensor_4_signed_norm", "sign_flip_factors", "sign_reference_dot_before",
              "sign_reference_dot_after", "sign_reference_sensor_index", "sign_reference_sensor_node_id",
              "sign_fallback_used", "sign_ambiguous_flag", "sign_fallback_reason", "sign_rule_name",
              "sign_rule_description", "sign_alignment_ready", "sign_reference_template_sensor_4"):
        out[k] = sp[k]
    return out


def relabel_one(task: tuple) -> dict:
    """Re-solve one stored structure, re-match against both templates, build the v2 label fields."""
    source, path = task
    path = Path(path)
    import generate_population_dataset_modes4 as gen
    from standalone_mode_matching_mmi import match_target_modes

    lib_orig, lib_v2 = _libs()
    with np.load(path, allow_pickle=False) as d:
        st = {k: d[k] for k in d.files if k in LABEL_FIELDS or k in ("params_json", "graph_node_ids", "Ng",
                                                                       "sample_index")}
    sampled = gen._parse_params_json(st)
    if not Z.is_ng2_balcony(sampled):
        raise RuntimeError(f"{path.name}: not an Ng = 2 balcony deck")
    if Path(str(st["reference_file"])).name != Z.TEMPLATE_ORIG.name:
        raise RuntimeError(f"{path.name}: stored reference_file {st['reference_file']}")
    t0 = time.time()
    p = gen.build_solver_params(sampled, n_candidate_modes=gen.N_CANDIDATE_MODES)
    sr = gen.run_solver(p, ref_x_fracs=gen.REF_X_FRACS, tol_x=gen.REF_SENSOR_TOL_X)
    kw = dict(candidate_channels=gen._candidate_channels_from_solve(sr, gen.MODE_MATCH_CONFIG.signature_config),
              candidate_participation=sr.participation, candidate_metadata=gen._candidate_metadata_from_solve(sr))
    m0 = match_target_modes(sr.phi_u3_rep, sr.freq_all_hz, lib_orig, gen.MODE_MATCH_CONFIG, **kw)
    stored_idx = np.asarray(st["matched_mode_indices"], dtype=int)
    orig_idx = np.asarray(m0.selected_idx, dtype=int)
    try:
        m1 = match_target_modes(sr.phi_u3_rep, sr.freq_all_hz, lib_v2, gen.MODE_MATCH_CONFIG, **kw)
    except ValueError as exc:
        # no candidate reaches the matcher's MAC threshold against v2: a generator run with v2 would have
        # rejected this structure.  No v2 labels; the threshold-free match is recorded for information.
        from dataclasses import replace
        mz = match_target_modes(sr.phi_u3_rep, sr.freq_all_hz, lib_v2,
                                replace(gen.MODE_MATCH_CONFIG, min_mac_threshold=0.0), **kw)
        return {"labels": None, "diag": {
            "source": source, "sample": path.name, "sample_index": int(st["sample_index"]),
            "key": Z.params_key(st["params_json"]), "v2_status": "infeasible", "error": str(exc),
            "stored_idx": stored_idx.tolist(), "orig_rematch_idx": orig_idx.tolist(),
            "orig_rematch_same": bool(np.array_equal(orig_idx, stored_idx)),
            "v2_idx_no_threshold": np.asarray(mz.selected_idx, int).tolist(),
            "v2_mac_no_threshold": np.asarray(mz.selected_mac, float).tolist(),
            "freq_all_hz": np.asarray(sr.freq_all_hz, float).tolist(),
            "stored_freq_maxdiff": float(np.max(np.abs(np.asarray(sr.freq_all_hz)[stored_idx]
                                                       - st["matched_freq_hz"])))}}
    new_idx = np.asarray(m1.selected_idx, dtype=int)

    # label fields of the v2 selection, computed from the re-solve
    fresh = label_payload(sr, new_idx, st["graph_node_ids"], sampled, Z.TEMPLATE_V2.name)
    # the same, for the stored selection against the original template: checks the label code on the re-solve
    check = label_payload(sr, stored_idx, st["graph_node_ids"], sampled, Z.TEMPLATE_ORIG.name)

    out = {}
    copied = []
    for j in range(4):
        k = next((k for k in range(4) if stored_idx[k] == new_idx[j] and Z.ORIG_REF_IDX[k] == Z.V2_REF_IDX[j]), None)
        copied.append(-1 if k is None else k)
    for f in COL2D:
        a = np.array(fresh[f], dtype=st[f].dtype, copy=True)
        for j, k in enumerate(copied):
            if k >= 0:
                a[:, j] = st[f][:, k]
        out[f] = a
    for f in COL1D:
        a = np.array(fresh[f], dtype=st[f].dtype, copy=True)
        for j, k in enumerate(copied):
            if k >= 0:
                a[j] = st[f][k]
        out[f] = a
    out["matched_mac"] = np.asarray(m1.selected_mac, dtype=st["matched_mac"].dtype)
    out["matched_composite_score"] = np.asarray(m1.selected_composite, dtype=st["matched_composite_score"].dtype)
    out["matched_ambiguity_flag"] = np.asarray(m1.ambiguity_flags, dtype=bool)
    out["matcher_result_json"] = np.asarray(m1.to_json())
    out["reference_file"] = np.asarray(Z.TEMPLATE_V2.name)
    out["sign_alignment_ready"] = np.asarray(bool(np.all(~out["sign_ambiguous_flag"])))
    out["sign_reference_template_sensor_4"] = np.asarray(fresh["sign_reference_template_sensor_4"], dtype=float)
    out["sign_rule_name"] = np.asarray(str(fresh["sign_rule_name"]))
    out["sign_rule_description"] = np.asarray(str(fresh["sign_rule_description"]))
    assert set(out) == set(LABEL_FIELDS), set(LABEL_FIELDS) ^ set(out)

    # diagnostics: the re-solve vs the stored labels
    sel_f = np.asarray(sr.freq_all_hz, dtype=float)
    diag = {
        "source": source, "sample": path.name, "sample_index": int(st["sample_index"]),
        "key": Z.params_key(st["params_json"]), "v2_status": "ok",
        "stored_idx": stored_idx.tolist(), "orig_rematch_idx": orig_idx.tolist(), "v2_idx": new_idx.tolist(),
        "orig_rematch_same": bool(np.array_equal(orig_idx, stored_idx)),
        "copied_from_stored_slot": copied,
        "v2_mac": np.asarray(m1.selected_mac, float).tolist(),
        "v2_freq_hz": out["matched_freq_hz"].tolist(),
        "freq_all_hz": sel_f.tolist(),
        # stored selection re-solved: frequencies and |shape| / signed shape / raw sensor shape (up to sign)
        "stored_freq_maxdiff": float(np.max(np.abs(sel_f[stored_idx] - st["matched_freq_hz"]))),
        "stored_abs_maxdiff": float(np.max(np.abs(check["y_mode_shape_abs"] - st["y_mode_shape_abs"]))),
        "stored_signed_maxdiff": float(np.max(np.abs(check["y_mode_shape_signed"] - st["y_mode_shape_signed"]))),
        "stored_S4_maxdiff": float(np.max(np.abs(check["S4"] - st["S4"]))),
        "stored_flips_same": bool(np.array_equal(check["sign_flip_factors"], st["sign_flip_factors"])),
        # the copied columns, recomputed: how far the byte-copy is from the re-solve
        "copied_freq_maxdiff": float(max([abs(fresh["matched_freq_hz"][j] - out["matched_freq_hz"][j])
                                          for j in range(4) if copied[j] >= 0] or [0.0])),
        "copied_signed_maxdiff": float(max([np.max(np.abs(fresh["y_mode_shape_signed"][:, j]
                                                           - out["y_mode_shape_signed"][:, j]))
                                            for j in range(4) if copied[j] >= 0] or [0.0])),
        "seconds": round(time.time() - t0, 3),
    }
    cells = Z.cell_test(out["phi_u3_sensor_4"], 2)
    diag["v2_cells_pass"] = all(c["pass"] for c in cells.values())
    diag["v2_ti"] = [cells[m]["ti"] for m in Z.MODES]
    diag["v2_span"] = [cells[m]["span"] for m in Z.MODES]
    diag["t2_above_b2"] = bool(out["matched_freq_hz"][3] > out["matched_freq_hz"][2])
    return {"labels": out, "diag": diag}


def label_file(source: str, sample_name: str) -> Path:
    return Z.LABELS_V2 / source / (Path(sample_name).stem + ".npz")


def find_affected(source: str) -> list[Path]:
    folder = Z.RELABEL_SOURCES[source]
    out = []
    for p in sorted(folder.glob("sample_*_Ng2_phase1_gnn.npz")):
        with np.load(p, allow_pickle=False) as d:
            if Z.is_ng2_balcony(json.loads(str(d["params_json"]))):
                out.append(p)
    return out


def run(workers: int, batch: int = 60, limit: int | None = None) -> int:
    if not Z.TEMPLATE_V2.exists():
        raise SystemExit("build the template first: --template")
    t0 = time.time()
    for source in Z.RELABEL_SOURCES:
        paths = find_affected(source)
        if limit:
            paths = paths[:limit]
        (Z.LABELS_V2 / source).mkdir(parents=True, exist_ok=True)
        todo = [p for p in paths if not label_file(source, p.name).exists()]
        print(f"[relabel] {source}: {len(paths)} Ng = 2 balcony structures, {len(todo)} to do", flush=True)
        for b in range(0, len(todo), batch):
            chunk = todo[b:b + batch]
            with ProcessPoolExecutor(max_workers=workers) as ex:          # a fresh pool per batch
                for p, res in zip(chunk, ex.map(relabel_one, [(source, str(p)) for p in chunk])):
                    f = label_file(source, p.name)
                    tmp = f.with_suffix(".tmp.npz")
                    np.savez(tmp, **(res["labels"] or {}), relabel_diag_json=np.asarray(json.dumps(res["diag"])),
                             params_sha256=np.asarray(res["diag"]["key"]),
                             v2_status=np.asarray(res["diag"]["v2_status"]),
                             stored_matched_mode_indices=np.asarray(res["diag"]["stored_idx"], dtype=np.int64))
                    os.replace(tmp, f)
            print(f"[relabel] {source}: {min(b + batch, len(todo))}/{len(todo)}  ({time.time() - t0:.0f} s)",
                  flush=True)
    write_index()
    return 0


def write_index() -> dict:
    rows = []
    for source in Z.RELABEL_SOURCES:
        for f in sorted((Z.LABELS_V2 / source).glob("*.npz")):
            with np.load(f, allow_pickle=False) as d:
                dg = json.loads(str(d["relabel_diag_json"]))
                rows.append({"params_sha256": str(d["params_sha256"]), "source": source,
                             "sample": dg["sample"], "sample_index": dg["sample_index"],
                             "v2_status": dg["v2_status"],
                             "label_file": f.relative_to(Z.LABELS_V2).as_posix(),
                             "stored_idx": " ".join(map(str, dg["stored_idx"])),
                             "v2_idx": " ".join(map(str, dg.get("v2_idx", [])))})
    keys = [r["params_sha256"] for r in rows]
    if len(set(keys)) != len(keys):
        raise RuntimeError("duplicate structure keys in data/labels_v2")
    Z.write_csv(Z.LABELS_V2 / "index.csv", rows)
    (Z.LABELS_V2 / "README.txt").write_text(
        "T23 relabel (R1) of the Ng = 2 balcony structures, written by pipeline/z_relabel.py --run.\n"
        "index.csv: params_sha256 (the structure key: SHA-256 of the sample's params_json string, UTF-8), source,\n"
        "sample (the stored file name), sample_index, label_file, stored_idx / v2_idx (FE mode indices B1 T1 B2 T2).\n"
        "<source>/<stem>.npz: the label fields of the sample under ref_modes_Ng2_Balcony_v2.npz (same names and dtypes\n"
        "as the stored sample), plus params_sha256, stored_matched_mode_indices and relabel_diag_json.\n"
        "Applied at load time by label_sets.py (label_set='v2').  MANIFEST.tsv: SHA-256 of every file.\n",
        encoding="utf-8")
    man = Z.write_hash_manifest(Z.LABELS_V2, Z.LABELS_V2 / "MANIFEST.tsv")
    print(f"[index] {len(rows)} structures; manifest {man}")
    return man


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--template", action="store_true")
    g.add_argument("--run", action="store_true")
    g.add_argument("--gates", action="store_true")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=None, help="first N per source (smoke tests)")
    a = ap.parse_args()
    if a.template:
        info = build_template_v2(write=True)
        print(json.dumps({k: v for k, v in info.items() if k != "template_modes"}, indent=1, default=str))
        for r in info["template_modes"]:
            print(f"  template mode {r['mode']:2d}  {r['freq_hz']:7.3f} Hz  TI {r['ti']:.3f}  span {r['span']:.3f}")
        return 0
    if a.run:
        return run(a.workers, limit=a.limit)
    import z_gates_t23
    return z_gates_t23.main(workers=a.workers)


if __name__ == "__main__":
    sys.exit(main())
