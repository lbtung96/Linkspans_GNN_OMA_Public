"""T24 checks (called by `pipeline/z_gen_unseen.py --check`; run through tools/run_stage.py).  NO network is loaded.

Per set (data/T24_unseen_in, data/T24_unseen_out):
  files      500 samples listed in test.txt, 125 per Ng, MANIFEST.tsv matches the files
  loading    label_sets.load_eval_dataset (EdgeGAT's Phase2AEdgeDataset): node input 400-d, edge input 800-d
             (cpsd_full) and 802-d (cpsd_full_orient: coherency + orientation); labels identical under 'orig' and 'v2'
             (the sets are v2-native)
  labels     y_freq_hz = float32(matched_freq_hz); |y_mode_shape_signed| = y_mode_shape_abs (1e-9); finite; every
             selected MAC >= 0.85; Ng = 2 balcony decks matched against the v2 template, others against production;
             the cell test passes in every slot; T2 above B2 (counted)
  records    the first 3 structures per Ng re-simulated in memory through h_common.resimulate_payload (the path of
             data/T13 and data/T11/paper_varexc) with SeedSequence([base, idx]): the five excitation-dependent
             arrays within 1e-5 (x_psd_row_scale relative), as tools/verify_records.py
  new        no structure key (SHA-256 of params_json) shared with the population, T5 fresh_test or the other set
  ranges     in: every sampled parameter inside the training ranges; out: the designated parameter inside its band
             beyond the range, every other one inside
Writes results/T24_unseen_test/: checks.json, extrapolation_shares.csv, parameter_ranges.csv.
"""

from __future__ import annotations

import contextlib
import io
import json
import time

import numpy as np

import z_common as Z
import z_gen_unseen as G

RESIM_PER_NG = 3


def _params_flat(p: dict) -> dict:
    return {"L_mm": p["L_mm"], "dy_mm": p["dy_mm"], "E": p["E"], "kz_kN_per_m": p["spring"]["kz_kN_per_m"],
            "nsm_total_mass_tonne": p["nsm"]["total_mass_tonne"], "bottom_x_frac": p["bottom_beam"]["x_frac"],
            "balcony_length_mm": p["balcony"]["length_mm"] if p["balcony"]["enable"] else np.nan}


def check_set(which: str, keys_other: dict, n_expected: int = 500, per_ng_expected: int = 125) -> tuple[dict, list[dict]]:
    import label_sets as LS
    import h_common as H
    root = G.SETS[which]["root"]
    base = G.SETS[which]["rec_base"]
    names = [s.strip() for s in (root / "test.txt").read_text(encoding="utf-8").splitlines() if s.strip()]
    paths = [root / "samples" / n for n in names]
    out: dict = {"n": len(paths)}
    per_ng = {ng: sum(f"_Ng{ng}_" in n for n in names) for ng in G.NG_VALUES}
    import csv
    man = {r["path"]: r for r in csv.DictReader((root / "MANIFEST.tsv").open(encoding="utf-8"), delimiter="\t")}
    man_ok = all(Z.sha256_file(p) == man[f"samples/{p.name}"]["sha256"] for p in paths)
    out["files"] = {"pass": len(paths) == n_expected and all(v == per_ng_expected for v in per_ng.values())
                    and all(p.exists() for p in paths) and man_ok, "per_ng": per_ng, "manifest_match": man_ok}

    # loading, as an evaluation would load them (no network)
    with contextlib.redirect_stdout(io.StringIO()):
        dso = LS.load_eval_dataset(paths, edge_feature_mode="cpsd_full_orient", label_set="orig")
        dsv = LS.load_eval_dataset(paths, edge_feature_mode="cpsd_full_orient", label_set="v2")
        dsc = LS.load_eval_dataset(paths[:8], edge_feature_mode="cpsd_full", label_set="orig")
    import torch
    same_v2 = all(torch.equal(a.ndata["y"], b.ndata["y"]) for a, b in zip(dso.graphs, dsv.graphs)) and \
        torch.equal(dso.labels, dsv.labels)
    out["loading"] = {"pass": bool(dso.node_feat_dim == 400 and dso.edge_feat_dim == 802 and dsc.edge_feat_dim == 800
                                   and same_v2 and len(dso) == len(paths)),
                      "node_feat_dim": dso.node_feat_dim, "edge_feat_dim_cpsd_full_orient": dso.edge_feat_dim,
                      "edge_feat_dim_cpsd_full": dsc.edge_feat_dim, "labels_orig_equal_v2": bool(same_v2)}

    lab_fail, cell_fail, mac_min, t2b2, ref_ok = [], [], 1.0, 0, True
    keys, rows = {}, []
    for p in paths:
        with np.load(p, allow_pickle=False) as d:
            pj = json.loads(str(d["params_json"]))
            ng = int(d["Ng"])
            ok = (np.array_equal(d["y_freq_hz"], np.asarray(d["matched_freq_hz"], dtype=np.float32))
                  and np.allclose(np.abs(d["y_mode_shape_signed"]), d["y_mode_shape_abs"], atol=1e-9, rtol=0)
                  and np.all(np.isfinite(d["y_mode_shape_signed"])) and d["y_mode_shape_signed"].shape[1] == 4
                  and d["x_psd"].shape[1] == 400 and d["edge_attr_cpsd_full"].shape[1] == 800
                  and int(d["excitation_seed_base"]) == base and int(d["excitation_seed_index"]) == int(d["sample_index"]))
            if not ok:
                lab_fail.append(p.name)
            mac_min = min(mac_min, float(np.min(d["matched_mac"])))
            ref = str(d["reference_file"])
            want = Z.TEMPLATE_V2.name if Z.is_ng2_balcony(pj) else (
                "ref_modes_Ng2_No_bal.npz" if ng == 2 else f"ref_modes_Ng{ng}.npz")
            ref_ok &= ref == want
            cells = Z.cell_test(d["phi_u3_sensor_4"], ng)
            if not all(c["pass"] for c in cells.values()):
                cell_fail.append(p.name)
            t2b2 += int(d["matched_freq_hz"][3] > d["matched_freq_hz"][2])
            keys[Z.params_key(d["params_json"])] = p.name
            ex = json.loads(str(d["t24_extrapolation_json"]))
            rows.append({"sample": p.name, "Ng": ng, "balcony": bool(pj["balcony"]["enable"]),
                         **_params_flat(pj), "extrap": ex})
    out["labels"] = {"pass": not lab_fail and not cell_fail and mac_min >= Z.C.SELECTED_MAC_GATE and ref_ok,
                     "label_field_failures": lab_fail[:10], "cell_test_failures": cell_fail[:10],
                     "min_selected_mac": mac_min, "reference_files_as_designed": bool(ref_ok),
                     "t2_above_b2": t2b2, "n": len(paths),
                     "ng2_balcony": sum(r["Ng"] == 2 and r["balcony"] for r in rows)}

    # records: re-simulated in memory
    t0 = time.time()
    worst = {k: 0.0 for k in H.EXC_KEYS}
    resim = []
    for ng in G.NG_VALUES:
        for p in [q for q in paths if f"_Ng{ng}_" in q.name][:RESIM_PER_NG]:
            with np.load(p, allow_pickle=False) as d:
                idx = int(d["sample_index"])
                st = {k: d[k] for k in H.EXC_KEYS}
            with contextlib.redirect_stdout(io.StringIO()):
                r = H.resimulate_payload(p, np.random.SeedSequence([base, idx]))
            for k in H.EXC_KEYS:
                a, b = np.asarray(r["features"][k], float), np.asarray(st[k], float)
                dif = np.abs(a - b)
                if k == "x_psd_row_scale":
                    dif = dif / np.maximum(1.0, np.abs(b))
                worst[k] = max(worst[k], float(dif.max()))
            resim.append(p.name)
    out["records"] = {"pass": max(worst.values()) < 1e-5, "tol": 1e-5, "n_resimulated": len(resim),
                      "max_abs_diff": worst, "seconds": round(time.time() - t0, 1)}

    clash = {k: v for k, v in keys.items() if k in keys_other}
    out["new_structures"] = {"pass": not clash and len(keys) == len(paths), "n_unique_keys": len(keys),
                             "clashes": list(clash.values())[:10]}
    keys_other.update({k: f"{which}/{v}" for k, v in keys.items()})

    # parameter ranges
    viol = []
    for r in rows:
        ng = r["Ng"]
        rng = G.in_ranges(ng)
        for prm in G.OUT_PARAMS:
            v = r[prm]
            if prm == "balcony_length_mm" and not np.isfinite(v):
                continue
            lo, hi = rng[prm]
            inside = lo - 1e-9 <= v <= hi + 1e-9
            if which in G.IN_LIKE or r["extrap"] is None or r["extrap"]["param"] != prm:
                if not inside:
                    viol.append(f"{r['sample']}:{prm}={v}")
            else:
                a, b = r["extrap"]["band"]
                if inside or not (a - 1e-9 <= v <= b + 1e-9):
                    viol.append(f"{r['sample']}:{prm}={v} not in band {a}-{b}")
    out["ranges"] = {"pass": not viol, "violations": viol[:10]}
    out["pass"] = all(v["pass"] for v in out.values() if isinstance(v, dict) and "pass" in v)
    return out, rows


def main() -> int:
    t0 = time.time()
    Z.T24_RESULTS.mkdir(parents=True, exist_ok=True)
    keys = {}
    for folder in Z.RELABEL_SOURCES.values():
        for f in folder.glob("sample_*_phase1_gnn.npz"):
            with np.load(f, allow_pickle=False) as d:
                keys[Z.params_key(d["params_json"])] = f.name
    res = {"n_reference_keys_population_fresh_test": len(keys)}
    shares, ranges = [], []
    for which in ("in", "out"):
        if not (G.SETS[which]["root"] / "test.txt").exists():
            res[which] = {"pass": False, "missing": True}
            continue
        res[which], rows = check_set(which, keys)
        print(f"[check {which}] " + "  ".join(f"{k} {v['pass']}" for k, v in res[which].items()
                                              if isinstance(v, dict)), flush=True)
        for ng in G.NG_VALUES:
            rr = [r for r in rows if r["Ng"] == ng]
            for prm in G.OUT_PARAMS:
                vals = np.array([r[prm] for r in rr], float)
                vals = vals[np.isfinite(vals)]
                lo, hi = G.in_ranges(ng)[prm]
                ranges.append({"set": which, "Ng": ng, "param": prm, "train_lo": lo, "train_hi": hi,
                               "n": int(vals.size), "min": float(vals.min()) if vals.size else np.nan,
                               "max": float(vals.max()) if vals.size else np.nan})
        if which == "out":
            for ng in list(G.NG_VALUES) + ["all"]:
                rr = [r for r in rows if ng == "all" or r["Ng"] == ng]
                for prm in G.OUT_PARAMS:
                    for side in ("low", "high"):
                        sel = [r for r in rr if r["extrap"]["param"] == prm and r["extrap"]["side"] == side]
                        bf = [r["extrap"]["beyond_frac_of_width"] for r in sel]
                        shares.append({"Ng": ng, "param": prm, "side": side, "n": len(sel),
                                       "share": round(len(sel) / len(rr), 4),
                                       "beyond_frac_mean": float(np.mean(bf)) if bf else np.nan,
                                       "beyond_frac_max": float(np.max(bf)) if bf else np.nan})
    cand = {}
    for which in ("in", "out"):
        f = G.SETS[which]["root"] / "candidates.csv"
        if f.exists():
            cr = Z.read_csv(f)
            cand[which] = {"n_candidates": len(cr), "n_accepted": sum(r["accepted"] == "True" for r in cr)}
            if which == "out":
                by = {}
                for r in cr:
                    e = json.loads(r["extrap"]) if r.get("extrap") else None
                    if e:
                        k = f"{e['param']}/{e['side']}"
                        by.setdefault(k, [0, 0])
                        by[k][0] += 1
                        by[k][1] += int(r["accepted"] == "True")
                cand[which]["acceptance_by_param_side"] = {k: {"candidates": a, "accepted": b,
                                                               "rate": round(b / a, 3)} for k, (a, b) in sorted(by.items())}
            else:
                by = {}
                for r in cr:
                    if r.get("within_gen_main") in ("True", True):
                        by.setdefault(r["ng"], [0, 0])
                        by[r["ng"]][0] += 1
                        by[r["ng"]][1] += int(r["accepted"] == "True")
                cand[which]["acceptance_by_ng_within_gen_main_draws"] = {
                    k: {"candidates": a, "accepted": b, "rate": round(b / a, 3)} for k, (a, b) in sorted(by.items())}
    res["candidates"] = cand
    res["pass"] = all(res[w]["pass"] for w in ("in", "out"))
    res["seconds"] = round(time.time() - t0, 1)
    res["note"] = "SEALED sets: no network was loaded or scored by this check."
    Z.write_json(Z.T24_RESULTS / "checks.json", res)
    Z.write_csv(Z.T24_RESULTS / "extrapolation_shares.csv", shares)
    Z.write_csv(Z.T24_RESULTS / "parameter_ranges.csv", ranges)
    print(json.dumps({w: res[w].get("pass") for w in ("in", "out")}, indent=1))
    return 0 if res["pass"] else 1
