"""T23 gates (called by `pipeline/z_relabel.py --gates`; run through tools/run_stage.py).

Writes results/T23_relabel_ng2/: gates.json, counts.json, relabel_per_structure.csv, cell_test_summary.csv,
override_coverage.csv.  Nothing under data/ is written.

  template      the original template is byte-identical (SHA-256); v2 differs only in the five index fields and
                equals its rebuild; template cells: original B2/T2 fail, v2 pass
  rematch_orig  the generator's matcher on the re-solved FE model reproduces the stored indices (original template)
  resolve       re-solved frequencies / shapes of the stored selection within 1e-5 of stored; the byte-copied
                columns (FE mode and template mode unchanged) within 1e-5 of their re-solve
  mac           every v2-selected MAC >= 0.85 (the s0 gate)
  order         T2 above B2 in frequency in every relabelled structure
  cells         the cell test (torsion index > 0.5 = torsion; span-energy share > 0.4 = second order) passes in
                every slot of every population structure (5500) and fresh_test structure under v2
  unaffected    the 4932 other population structures (and 449 fresh_test ones): every label field byte-identical
                under v2 and orig
  features      Phase2AEdgeDataset under v2 vs orig: node input, edge input and edges identical; node labels
                identical except in the relabelled structures; record pools agree (records.VariantSet)
  coverage      every Ng = 2 balcony sample of every stored set (population, T5, T11, T13, T17, T22) has a v2
                entry and the same stored labels as its source, so the override is uniform across pools
  leknes        the v2 template on Leknes's FE model, no hand fixes, gives the hand-corrected target [2, 3, 4, 6]
                (frequencies as in phase3_real_graphs); the real-bridge paths read the original template
"""

from __future__ import annotations

import contextlib
import io
import json
import time
from pathlib import Path

import numpy as np

import z_common as Z
import z_relabel as R

TOL = 1e-5
META = ("Ng", "params_json", "reference_file", "sample_index")


def _light(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as d:
        return {k: d[k] for k in META + R.LABEL_FIELDS}


def g_template() -> dict:
    info = R.build_template_v2(write=False)
    have = np.load(Z.TEMPLATE_V2, allow_pickle=False)
    orig = np.load(Z.TEMPLATE_ORIG, allow_pickle=False)
    diff = [k for k in orig.files if not np.array_equal(orig[k], have[k])]
    i2 = np.asarray(Z.V2_REF_IDX)
    consistent = (np.array_equal(have["Phi_u3_target_library"][:, :, 0], have["Phi_u3_ref"][:, i2])
                  and np.array_equal(have["Phi_u2_target_library"][:, :, 0], have["Phi_u2_ref"][:, i2])
                  and np.array_equal(have["freq_hz_target_library"][:, 0], have["freq_hz_ref"][i2])
                  and np.array_equal(have["library_mode_indices"][:, 0], i2)
                  and all(have[k].dtype == orig[k].dtype and have[k].shape == orig[k].shape for k in orig.files))
    ok = consistent and (info["orig_sha256"] == Z.TEMPLATE_ORIG_SHA256 and sorted(diff) == sorted(R.TEMPLATE_INDEX_FIELDS)
          and list(have.files) == list(orig.files)
          and have["ref_mode_indices_0based"].tolist() == list(Z.V2_REF_IDX)
          and all(c["pass"] for c in info["v2_cells"].values())
          and not all(c["pass"] for c in info["orig_cells"].values()))
    return {"pass": bool(ok), "orig_sha256": info["orig_sha256"], "v2_sha256": Z.sha256_file(Z.TEMPLATE_V2),
            "fields_differing": diff, "orig_cells": info["orig_cells"], "v2_cells": info["v2_cells"],
            "template_modes": info["template_modes"]}


def relabel_table() -> tuple[list[dict], list[dict]]:
    rows, raw = [], []
    for r in Z.read_csv(Z.LABELS_V2 / "index.csv"):
        with np.load(Z.LABELS_V2 / r["label_file"], allow_pickle=False) as d:
            dg = json.loads(str(d["relabel_diag_json"]))
        raw.append(dg)
        row = {"source": dg["source"], "sample": dg["sample"], "sample_index": dg["sample_index"],
               "v2_status": dg["v2_status"], "stored_idx": " ".join(map(str, dg["stored_idx"])),
               "orig_rematch_same": dg["orig_rematch_same"]}
        if dg["v2_status"] == "ok":
            row["v2_idx"] = " ".join(map(str, dg["v2_idx"]))
            for j, m in enumerate(Z.MODES):
                row[f"changed_{m}"] = int(dg["v2_idx"][j] != dg["stored_idx"][j])
                row[f"recomputed_{m}"] = int(dg["copied_from_stored_slot"][j] < 0)
                row[f"v2_mac_{m}"] = dg["v2_mac"][j]
                row[f"v2_freq_{m}_hz"] = dg["v2_freq_hz"][j]
                row[f"v2_ti_{m}"] = dg["v2_ti"][j]
                row[f"v2_span_{m}"] = dg["v2_span"][j]
            row["t2_above_b2"] = dg["t2_above_b2"]
            row["v2_cells_pass"] = dg["v2_cells_pass"]
        else:
            row["v2_idx_no_threshold"] = " ".join(map(str, dg["v2_idx_no_threshold"]))
            row["v2_mac_no_threshold"] = " ".join(f"{x:.3f}" for x in dg["v2_mac_no_threshold"])
        rows.append(row)
    return rows, raw


def g_relabel(raw: list[dict]) -> dict:
    ok = [d for d in raw if d["v2_status"] == "ok"]
    out = {"n_structures": len(raw), "n_ok": len(ok),
           "unavailable": [f"{d['source']}/{d['sample']}" for d in raw if d["v2_status"] != "ok"],
           "by_source": {s: {"n": sum(d["source"] == s for d in raw),
                             "ok": sum(d["source"] == s for d in ok)} for s in Z.RELABEL_SOURCES}}
    out["rematch_orig"] = {"pass": all(d["orig_rematch_same"] for d in raw),
                           "n_same": sum(d["orig_rematch_same"] for d in raw), "n": len(raw)}
    fmax = max(d["stored_freq_maxdiff"] for d in raw)
    amax = max(d["stored_abs_maxdiff"] for d in ok)
    smax = max(d["stored_signed_maxdiff"] for d in ok)
    cf = max(d["copied_freq_maxdiff"] for d in ok)
    cs = max(d["copied_signed_maxdiff"] for d in ok)
    out["resolve"] = {"pass": max(fmax, amax, smax, cf, cs) < TOL, "tol": TOL,
                      "stored_selection_freq_maxdiff_hz": fmax, "stored_selection_abs_shape_maxdiff": amax,
                      "stored_selection_signed_shape_maxdiff": smax, "copied_columns_freq_maxdiff_hz": cf,
                      "copied_columns_signed_shape_maxdiff": cs}
    macs = np.array([d["v2_mac"] for d in ok])
    out["mac"] = {"pass": bool(macs.min() >= Z.C.SELECTED_MAC_GATE), "gate": Z.C.SELECTED_MAC_GATE,
                  "min_per_slot": dict(zip(Z.MODES, macs.min(0).round(4).tolist())),
                  "min_per_slot_population": dict(zip(Z.MODES, np.array(
                      [d["v2_mac"] for d in ok if d["source"] == "population"]).min(0).round(4).tolist()))}
    out["order"] = {"pass": all(d["t2_above_b2"] for d in ok), "n_t2_above_b2": sum(d["t2_above_b2"] for d in ok),
                    "n": len(ok)}
    out["cells_relabelled"] = {"pass": all(d["v2_cells_pass"] for d in ok),
                               "n_pass": sum(d["v2_cells_pass"] for d in ok), "n": len(ok)}
    ch = {}
    for s in Z.RELABEL_SOURCES:
        dd = [d for d in ok if d["source"] == s]
        ch[s] = {"n": len(dd),
                 "fe_mode_changed": {m: sum(d["v2_idx"][j] != d["stored_idx"][j] for d in dd)
                                     for j, m in enumerate(Z.MODES)},
                 "column_recomputed": {m: sum(d["copied_from_stored_slot"][j] < 0 for d in dd)
                                       for j, m in enumerate(Z.MODES)},
                 "any_label_changed": sum(any(d["copied_from_stored_slot"][j] != j for j in range(4)) for d in dd),
                 "new_b2_is_stored_t2": sum(d["v2_idx"][2] == d["stored_idx"][3] for d in dd),
                 "v2_t2_fe_mode_hist": {str(k): sum(d["v2_idx"][3] == k for d in dd)
                                        for k in sorted({d["v2_idx"][3] for d in dd})}}
    out["changes"] = ch
    return out


def g_cells_and_unaffected() -> tuple[dict, list[dict]]:
    import label_sets as LS
    summ = []
    res = {}
    for source, folder in Z.RELABEL_SOURCES.items():
        files = sorted(folder.glob("sample_*_phase1_gnn.npz"))
        n_aff = n_unaff = n_unaff_identical = n_unavail = 0
        cells_v2 = cells_orig = 0
        fail_v2 = []
        per_ng = {}
        for f in files:
            st = _light(f)
            ng = int(st["Ng"])
            co = Z.cell_test(st["phi_u3_sensor_4"], ng)
            try:
                v2 = LS.override_payload(st, "v2")
            except LS.LabelUnavailable:
                n_unavail += 1
                continue
            cv = Z.cell_test(v2["phi_u3_sensor_4"], ng)
            okv, oko = all(c["pass"] for c in cv.values()), all(c["pass"] for c in co.values())
            cells_v2 += okv
            cells_orig += oko
            if not okv:
                fail_v2.append(f.name)
            p = per_ng.setdefault(ng, {"n": 0, "cells_orig": 0, "cells_v2": 0})
            p["n"] += 1
            p["cells_orig"] += oko
            p["cells_v2"] += okv
            if v2 is st:
                n_unaff += 1
                n_unaff_identical += 1           # the very same arrays: byte-identical by identity
            else:
                n_aff += 1
            # byte check of every label field against the file, independent of the identity shortcut
            if v2 is st:
                with np.load(f, allow_pickle=False) as d:
                    same = all(np.array_equal(d[k], v2[k]) and d[k].dtype == v2[k].dtype for k in R.LABEL_FIELDS)
                n_unaff_identical -= int(not same)
        for ng, p in sorted(per_ng.items()):
            summ.append({"source": source, "Ng": ng, **p})
        res[source] = {"n_files": len(files), "n_relabelled": n_aff, "n_unaffected": n_unaff,
                       "n_unaffected_byte_identical": n_unaff_identical, "n_unavailable_v2": n_unavail,
                       "cells_pass_orig": cells_orig, "cells_pass_v2": cells_v2, "cells_fail_v2": fail_v2[:20]}
    pop = res["population"]
    gate = {"pass": bool(pop["cells_pass_v2"] == pop["n_files"] == 5500
                         and res["fresh_test"]["cells_pass_v2"] == res["fresh_test"]["n_files"]
                         - res["fresh_test"]["n_unavailable_v2"]
                         and all(r["n_unaffected"] == r["n_unaffected_byte_identical"] for r in res.values())
                         and pop["n_unaffected"] == 4932 and pop["n_relabelled"] == 568),
            **res}
    return gate, summ


def g_features(n_unaffected: int = 100) -> dict:
    import EdgeGATConv_Modal_GNN as eg
    import label_sets as LS
    import torch
    folder = Z.C.POP_BROADBAND
    aff = [folder / r["sample"] for r in Z.read_csv(Z.LABELS_V2 / "index.csv") if r["source"] == "population"]
    names = set(p.name for p in aff)
    unaff = [p for p in sorted(folder.glob("sample_*_phase1_gnn.npz")) if p.name not in names][::49][:n_unaffected]
    paths = aff + unaff
    kw = dict(edge_feature_mode="cpsd_full_orient", shape_target_mode="signed", expected_n_modes=4)
    d0 = eg.Phase2AEdgeDataset(paths, **kw)                         # module default (orig)
    do = LS.load_eval_dataset(paths, edge_feature_mode="cpsd_full_orient", label_set="orig")
    dv = LS.load_eval_dataset(paths, edge_feature_mode="cpsd_full_orient", label_set="v2")
    same_feat = same_orig = True
    y_changed_aff = y_same_unaff = 0
    for i in range(len(paths)):
        a, b, c = d0.graphs[i], do.graphs[i], dv.graphs[i]
        for g in (b, c):
            ea, eb = a.edges(), g.edges()
            same_feat &= bool(torch.equal(a.ndata["x"], g.ndata["x"]) and torch.equal(a.edata["edge_x"], g.edata["edge_x"])
                              and torch.equal(ea[0], eb[0]) and torch.equal(ea[1], eb[1]))
        same_orig &= bool(torch.equal(a.ndata["y"], b.ndata["y"]) and torch.equal(d0.labels[i], do.labels[i]))
        if i < len(aff):
            y_changed_aff += int(not torch.equal(a.ndata["y"], c.ndata["y"]))
        else:
            y_same_unaff += int(torch.equal(a.ndata["y"], c.ndata["y"]) and torch.equal(d0.labels[i], dv.labels[i]))
    # record pools: the same structures under two records give identical labels under v2 (VariantSet checks)
    import records as REC
    import h_common as H
    tr = [H.TRAINVAL_DIR / n for n in H.read_list(H.TRAIN_LIST)]
    pools = [H.TRAINVAL_DIR, Z.DATA / "T13" / "rec1" / "samples"]
    eg.set_label_set("v2")
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            vs = REC.build_variant_set(eg.Phase2AEdgeDataset, tr, pools, run_dir=Path(Z.T23_RESULTS), start_epoch=0,
                                       **kw)
        pools_ok, pools_err = True, ""
    except RuntimeError as exc:
        pools_ok, pools_err = False, str(exc)
    finally:
        eg.set_label_set("orig")
    draws = Path(Z.T23_RESULTS) / "variant_draws.csv"
    if draws.exists():
        draws.unlink()
    n_aff_tr = sum(1 for p in tr if p.name in names)
    return {"pass": bool(same_feat and same_orig and y_changed_aff == len(aff) and y_same_unaff == len(unaff)
                         and pools_ok),
            "n_relabelled_checked": len(aff), "n_unaffected_checked": len(unaff),
            "node_edge_inputs_identical_v2_orig_default": same_feat,
            "orig_identical_to_module_default": same_orig,
            "relabelled_node_labels_changed": y_changed_aff, "unaffected_labels_identical": y_same_unaff,
            "variant_set_N600_two_pools_v2": {"pass": pools_ok, "error": pools_err, "n_train": len(tr),
                                              "n_relabelled_in_train": n_aff_tr}}


def g_coverage() -> tuple[dict, list[dict]]:
    import label_sets as LS
    idx = {r["params_sha256"]: r for r in Z.read_csv(Z.LABELS_V2 / "index.csv")}
    src_cache: dict = {}

    def source_labels(r):
        k = r["params_sha256"]
        if k not in src_cache:
            folder = Z.RELABEL_SOURCES[r["source"]]
            with np.load(folder / r["sample"], allow_pickle=False) as d:
                src_cache[k] = {f: d[f] for f in ("matched_mode_indices", "y_mode_shape_signed", "y_freq_hz")}
        return src_cache[k]
    rows = []
    for name, folder in Z.SCAN_SETS.items():
        if not folder.exists():
            continue
        n = n_bal = n_cov = n_same = n_idx_same = n_unavail = 0
        maxdiff = 0.0
        for f in sorted(folder.glob("*_Ng2*.npz")):
            n += 1
            with np.load(f, allow_pickle=False) as d:
                pj = d["params_json"]
                if not Z.is_ng2_balcony(json.loads(str(pj))):
                    continue
                n_bal += 1
                k = Z.params_key(pj)
                if k not in idx:
                    continue
                n_cov += 1
                s = source_labels(idx[k])
                n_same += int(all(np.array_equal(d[x], s[x]) for x in s))
                n_idx_same += int(np.array_equal(d["matched_mode_indices"], s["matched_mode_indices"]))
                maxdiff = max(maxdiff, max(float(np.max(np.abs(np.asarray(d[x], float) - np.asarray(s[x], float))))
                                           for x in ("y_mode_shape_signed", "y_freq_hz")))
                if idx[k]["v2_status"] != "ok":
                    n_unavail += 1
        rows.append({"set": name, "n_ng2_files": n, "n_ng2_balcony": n_bal, "n_covered": n_cov,
                     "n_stored_labels_byte_equal_source": n_same, "n_matched_idx_equal_source": n_idx_same,
                     "stored_label_maxdiff_vs_source": maxdiff, "n_unavailable_v2": n_unavail})
    # T5 fresh_test_paperexc was generated by a second generator run (re-solved): its stored labels equal
    # fresh_test's up to the eigensolver's ~1e-12, not byte for byte.  The override needs the same structure
    # and the same stored selection (label_sets checks matched_mode_indices); the labels it applies are the
    # source's, so the same structure reads the same v2 labels in every set.
    ok = all(r["n_covered"] == r["n_ng2_balcony"] == r["n_matched_idx_equal_source"]
             and r["stored_label_maxdiff_vs_source"] < TOL for r in rows)
    _ = LS  # the loader reads the same index
    return {"pass": bool(ok), "n_sets": len(rows)}, rows


def g_leknes() -> dict:
    import generate_population_dataset_modes4 as gen
    import infer_phase2a_deterministic_edgegat as IDE
    from copy import deepcopy
    from standalone_mode_matching_mmi import load_reference_mode_library, match_target_modes
    params = deepcopy(IDE._build_params("Leknes"))
    params["nmodes"] = gen.N_CANDIDATE_MODES
    swap = params.pop("mode_col_swap", None)
    override = params.pop("mode_candidate_override", None)
    with contextlib.redirect_stdout(io.StringIO()):
        sr = gen.run_solver(params, ref_x_fracs=gen.REF_X_FRACS, tol_x=gen.REF_SENSOR_TOL_X)
    kw = dict(candidate_channels=gen._candidate_channels_from_solve(sr, gen.MODE_MATCH_CONFIG.signature_config),
              candidate_participation=sr.participation, candidate_metadata=gen._candidate_metadata_from_solve(sr))
    lib0 = gen.load_reference_library_for_ng_variant(gen.REF_DIR, 2, params)
    m0 = match_target_modes(sr.phi_u3_rep, sr.freq_all_hz, lib0, gen.MODE_MATCH_CONFIG, **kw)
    hand = IDE.apply_mode_candidate_override(m0, override, swap, sr.freq_all_hz)
    hidx = np.asarray(hand.selected_idx, int).copy()
    if swap is not None:
        i, j = int(swap[0]), int(swap[1])
        hidx[[i, j]] = hidx[[j, i]]
    lib2 = load_reference_mode_library(Z.TEMPLATE_V2.name, target_names=gen.MODE_NAMES)
    m2 = match_target_modes(sr.phi_u3_rep, sr.freq_all_hz, lib2, gen.MODE_MATCH_CONFIG, **kw)
    v2idx = np.asarray(m2.selected_idx, int)
    stored = np.load(Z.REPO / "phase3_real_graphs" / "Leknes" / "phase3_dataset.npz", allow_pickle=False)
    fe_f = np.asarray(stored["fe_target_freq_hz"], float)
    f_v2 = np.asarray(sr.freq_all_hz[v2idx], float)
    return {"pass": bool(v2idx.tolist() == [2, 3, 4, 6] == hidx.tolist() and np.max(np.abs(f_v2 - fe_f)) < 1e-3
                         and lib0.source_file.endswith(Z.TEMPLATE_ORIG.name)
                         and gen.REF_FILE_PATTERN_NG2_BALCONY == Z.TEMPLATE_ORIG.name),
            "orig_template_matcher_idx": np.asarray(m0.selected_idx, int).tolist(),
            "hand_corrected_idx": hidx.tolist(), "v2_template_idx_no_hand_fixes": v2idx.tolist(),
            "v2_mac": np.asarray(m2.selected_mac, float).round(4).tolist(),
            "v2_freq_hz": f_v2.round(4).tolist(), "stored_fe_target_freq_hz": fe_f.round(4).tolist(),
            "real_bridge_paths_template": gen.REF_FILE_PATTERN_NG2_BALCONY,
            "note": "s6_decomposition / u_decomposition / r_excitation_realism / infer_phase2a_deterministic_edgegat "
                    "re-derive real-bridge FE targets through generate_population_dataset_modes4."
                    "load_reference_library_for_ng_variant, i.e. REF_FILE_PATTERN_NG2_BALCONY = the original "
                    "template (byte-identical), plus Leknes's hand fixes; s5_zeroshot / h_real read the stored "
                    "targets of phase3_real_graphs / field_inputs_v2.  Nothing there reads the v2 template, so the "
                    "real bridges' targets do not change."}


def split_counts() -> dict:
    aff = {r["sample"] for r in Z.read_csv(Z.LABELS_V2 / "index.csv") if r["source"] == "population"}
    out = {}
    for d in (Z.DATA / "splits", Z.DATA / "splits_v2"):
        if not d.exists():
            continue
        for f in sorted(d.glob("*.txt")):
            names = [s.strip() for s in f.read_text(encoding="utf-8").splitlines() if s.strip()]
            out[f"{d.name}/{f.name}"] = {"n": len(names), "n_relabelled": sum(Path(n).name in aff for n in names)}
    ft = [r for r in Z.read_csv(Z.LABELS_V2 / "index.csv") if r["source"] == "fresh_test"]
    out["T5/fresh_test (and fresh_test_paperexc)"] = {"n": 500, "n_relabelled": sum(r["v2_status"] == "ok" for r in ft),
                                                     "n_unavailable_v2": sum(r["v2_status"] != "ok" for r in ft)}
    return out


def main(workers: int = 1) -> int:  # noqa: ARG001  (single process: mostly file reads)
    t0 = time.time()
    Z.T23_RESULTS.mkdir(parents=True, exist_ok=True)
    gates: dict = {}
    gates["template"] = g_template()
    print(f"[gate] template {gates['template']['pass']}", flush=True)
    rows, raw = relabel_table()
    Z.write_csv(Z.T23_RESULTS / "relabel_per_structure.csv", rows)
    rl = g_relabel(raw)
    for k in ("rematch_orig", "resolve", "mac", "order", "cells_relabelled"):
        gates[k] = rl.pop(k)
        print(f"[gate] {k} {gates[k]['pass']}", flush=True)
    gates["cells_unaffected"], cs = g_cells_and_unaffected()
    Z.write_csv(Z.T23_RESULTS / "cell_test_summary.csv", cs)
    print(f"[gate] cells/unaffected {gates['cells_unaffected']['pass']}  ({time.time() - t0:.0f} s)", flush=True)
    gates["features"] = g_features()
    print(f"[gate] features {gates['features']['pass']}  ({time.time() - t0:.0f} s)", flush=True)
    gates["coverage"], cov = g_coverage()
    Z.write_csv(Z.T23_RESULTS / "override_coverage.csv", cov)
    print(f"[gate] coverage {gates['coverage']['pass']}  ({time.time() - t0:.0f} s)", flush=True)
    gates["leknes"] = g_leknes()
    print(f"[gate] leknes {gates['leknes']['pass']}", flush=True)
    tc = Z.T23_RESULTS / "trainer_check.json"
    if tc.exists():
        gates["orig_bit_identical_trainer"] = json.loads(tc.read_text(encoding="utf-8"))
    gates["pass"] = all(v["pass"] for v in gates.values() if isinstance(v, dict) and "pass" in v)
    counts = {**rl, "splits": split_counts(), "seconds": round(time.time() - t0, 1)}
    Z.write_json(Z.T23_RESULTS / "gates.json", gates)
    Z.write_json(Z.T23_RESULTS / "counts.json", counts)
    print(json.dumps({k: (v["pass"] if isinstance(v, dict) and "pass" in v else v) for k, v in gates.items()},
                     indent=1))
    print(json.dumps(counts["changes"], indent=1))
    return 0 if gates["pass"] else 1
