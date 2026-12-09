"""T25 mask arm (EC-30 / EC-41) - the masked + propagated training inputs.

    python tools/run_stage.py pipeline/d_mask_prepare.py --part data --pilot 5 --workers 6   # 5 per Ng -> data/T25_mask_pilot
    python tools/run_stage.py pipeline/d_mask_prepare.py --part load --pilot 5               # loads in VariantSet (no training)
    python tools/run_stage.py pipeline/d_mask_prepare.py --part data --workers 6             # all 2000 -> data/T25_mask
    python tools/run_stage.py pipeline/d_mask_prepare.py --part load

Design and the layout draw: d_mask_common.py and results/T25_downstream/mask_arm/DESIGN.md.

Per structure (worker):
  1. re-simulate with its own record SeedSequence([20261125, idx]) (h_common.resimulate_payload) and compare
     the dense features, graph and labels with the stored T13 sample (data/T13/trainval_N2000, read only):
     the dense reproduction gate (x_psd_resim_maxdiff etc., <= 1e-5);
  2. resolve the layout menu, draw the structure's K layouts (seed [20261320, idx]);
  3. per pool k: features of layout k (dense: the stored T13 arrays, byte for byte; sparse: the propagated
     inputs of d_mask_common.masked_features), written as the T13 sample with h_common.EXC_KEYS replaced and
     five mask_* keys added -> <root>/pool{k}/samples/<name>, read back and checked (every other key
     byte-identical to T13; dims; finite; row max 1; |edge| <= 1; no unreached node; the sensor rows equal the
     dense stored rows <= 1e-5; optionally the arrays equal E14's own `propagated_inputs` exactly);
  4. one <root>/checks/<stem>.json per structure (written last: a structure with a check file is complete).
Batches of 4 x workers structures, a fresh process pool per batch (README, Running notes), resumable.

--part data ends with the summary: results/T25_downstream/mask_arm/<tag>_{samples.csv, gates.json}
(tag = pilot | full), with timings, disk per sample and the extrapolated full cost.
--part load: fr_train's loader on the written pools (records.build_variant_set over eg.Phase2AEdgeDataset,
edge mode cpsd_full_orient), the label / graph / orientation identity with the T13 samples, one epoch of
EpochLoader batches.  No training.  -> <tag>_load_check.json
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

import d_mask_common as M  # noqa: E402

H, C = M.H, M.C
TOL = 1e-5
EXC_KEYS = H.EXC_KEYS


def _load(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as d:
        return {k: d[k] for k in d.files}


def _maxdiff(a, b) -> float:
    return float(np.abs(np.asarray(a, float) - np.asarray(b, float)).max())


def _relmax(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float((np.abs(a - b) / np.maximum(np.abs(b), 1e-300)).max())


def _init_worker() -> None:
    import torch
    torch.set_num_threads(1)


def _check_root(root: Path) -> None:
    """New data only: never a folder inside a hard-linked set."""
    r = Path(root).resolve()
    if r not in (M.DATA_ROOT.resolve(), M.PILOT_ROOT.resolve(), M.T28_DATA_ROOT.resolve(), M.T28_PILOT_ROOT.resolve()):
        raise SystemExit(f"refusing to write outside the mask data roots: {r}")


def done(root: Path, name: str) -> bool:
    chk = Path(root) / "checks" / (Path(name).stem + ".json")
    return chk.exists() and all((M.pool_dir(root, k) / name).exists() for k in range(M.K))


# ---------------------------------------------------------------- worker
def structure_job(job: tuple) -> dict:
    name, root, e14_check, menu_name = job
    import generate_population_dataset_modes4 as gen
    import simulate_uniform_inertial_u3_white_noise as SIM

    root = Path(root)
    chk = root / "checks" / (Path(name).stem + ".json")
    if done(root, name):
        return json.loads(chk.read_text(encoding="utf-8"))
    t0 = time.time()
    src = M.SRC_DIR / name
    st = _load(src)
    idx = H.sample_index(name)
    seed = H.exc_seed(M.REC_BASE, idx)
    res = H.resimulate_payload(src, seed)
    fs = float(SIM.FS)
    a3 = res["a3"]
    if a3.shape[1] != int(round(SIM.T_TOTAL * fs)):
        raise RuntimeError(f"{name}: record length {a3.shape[1]}")
    f = res["features"]
    dense = {
        "graph_ids_equal": bool(np.array_equal(res["graph_node_ids"], st["graph_node_ids"])),
        "edge_index_equal": bool(np.array_equal(res["edge_index"], st["edge_index"])),
        "x_psd_resim_maxdiff": _maxdiff(f["x_psd"], st["x_psd"]),
        "x_psd_row_scale_resim_relmax": _relmax(f["x_psd_row_scale"], st["x_psd_row_scale"]),
        "edge_full_resim_maxdiff": _maxdiff(f["edge_attr_cpsd_full"], st["edge_attr_cpsd_full"]),
        "edge_cpsd8_resim_maxdiff": _maxdiff(f["edge_attr_cpsd"], st["edge_attr_cpsd"]),
        "edge_cpsd_res_resim_maxdiff": _maxdiff(f["edge_attr_cpsd_resonance"], st["edge_attr_cpsd_resonance"]),
        "label_freq_resim_maxdiff_hz": _maxdiff(res["freq_selected_hz"], st["matched_freq_hz"]),
        "label_shape_abs_resim_maxdiff": _maxdiff(res["y_mode_shape_abs"], st["y_mode_shape_abs"]),
    }
    t_resim = time.time() - t0

    sampled = gen._parse_params_json(st)
    coords = np.asarray(st["coords_xy_mm"], dtype=np.float64)
    ei = np.asarray(st["edge_index"], dtype=np.int64)
    freq_bins = np.asarray(st["freq_bins_hz"], dtype=np.float64)
    n_nodes = int(st["graph_node_ids"].size)
    menu, dropped = M.layout_menu(coords, sampled, menu_name)
    layouts = M.draw_layouts(idx, menu, menu_name)

    pools, e14_done = [], False
    for k, lay in enumerate(layouts):
        t1 = time.time()
        s = lay["sensors"]
        if lay["family"] == "dense":
            feats = {key: st[key] for key in EXC_KEYS}
            pdiag = {"reach_rms_min_over_sensor_mean": 1.0, "unreached_nodes": 0}
        else:
            feats, pdiag = M.masked_features(a3, fs, s, ei, freq_bins, st["edge_attr_cpsd_matched_freq_hz"])
        t_feat = time.time() - t1
        payload = dict(st)
        for key in EXC_KEYS:
            new = np.asarray(feats[key]).astype(st[key].dtype, copy=False)
            if new.shape != st[key].shape:
                raise RuntimeError(f"{name} pool {k}: {key} shape {new.shape} != stored {st[key].shape}")
            payload[key] = new
        payload.update({"mask_layout": np.asarray(lay["label"]), "mask_family": np.asarray(lay["family"]),
                        "mask_n_per_line": np.asarray(lay["n"], dtype=np.int64),
                        "mask_sensor_nodes": np.asarray(s, dtype=np.int64),
                        "mask_pool": np.asarray(k, dtype=np.int64)})
        dst = M.pool_dir(root, k) / name
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_suffix(".tmp")
        with tmp.open("wb") as fh:
            np.savez(fh, **payload)
        os.replace(tmp, dst)
        t_write = time.time() - t1 - t_feat

        back = _load(dst)
        copied = [key for key in st if key not in EXC_KEYS]
        not_identical = [key for key in copied if not (back[key].dtype == st[key].dtype and back[key].shape == st[key].shape
                                                       and np.array_equal(back[key], st[key]))]
        x, e = back["x_psd"], back["edge_attr_cpsd_full"]
        finite = all(bool(np.all(np.isfinite(back[key]))) for key in EXC_KEYS)
        row = {"pool": k, "layout": lay["label"], "family": lay["family"], "n_per_line": lay["n"],
               "n_sensors": int(s.size), "sensor_frac": round(s.size / n_nodes, 4),
               "keys_not_identical": ";".join(not_identical),
               "same_key_set": sorted(back) == sorted(list(st) + list(M.MASK_KEYS)),
               "x_shape_ok": x.shape == (n_nodes, 400), "edge_shape_ok": e.shape == (ei.shape[1], 800),
               "finite": finite,
               "x_rowmax_min": float(np.abs(x).max(axis=1).min()), "x_rowmax_max": float(np.abs(x).max(axis=1).max()),
               "edge_absmax": float(np.abs(e).max()),
               "sensor_rows_vs_dense_maxdiff": _maxdiff(x[s], st["x_psd"][s]),
               "x_vs_dense_maxdiff": _maxdiff(x, st["x_psd"]),
               "edge_vs_dense_maxdiff": _maxdiff(e, st["edge_attr_cpsd_full"]),
               **pdiag, "feat_s": round(t_feat, 3), "write_s": round(t_write, 3), "bytes": dst.stat().st_size}
        # E14's own function must give the same arrays, bit for bit (all layouts, or the first sparse one)
        if lay["family"] != "dense" and (e14_check == "all" or (e14_check == "first" and not e14_done)):
            S2, _ = M._e14()
            t2 = time.time()
            x14, ea14, _, unr14 = S2.propagated_inputs(a3, fs, s, ei, freq_bins)
            row["e14_x_maxdiff"] = _maxdiff(x, x14)
            row["e14_edge_maxdiff"] = _maxdiff(e, ea14)
            row["e14_unreached"] = int(unr14)
            row["e14_check_s"] = round(time.time() - t2, 3)
            e14_done = True
        row["pass"] = bool(not not_identical and row["same_key_set"] and row["x_shape_ok"] and row["edge_shape_ok"]
                           and finite and abs(row["x_rowmax_min"] - 1) <= 1e-9 and abs(row["x_rowmax_max"] - 1) <= 1e-9
                           and row["edge_absmax"] <= 1 + 1e-5 and row["unreached_nodes"] == 0
                           and row["sensor_rows_vs_dense_maxdiff"] <= TOL
                           and row.get("e14_x_maxdiff", 0.0) == 0.0 and row.get("e14_edge_maxdiff", 0.0) == 0.0)
        pools.append(row)

    out = {"sample": name, "Ng": int(st["Ng"]), "sample_index": idx, "n_nodes": n_nodes,
           "n_edges_dir": int(ei.shape[1]), "exc_seed": H.seed_repr(seed),
           "layout_seed": f"SeedSequence([{M.MASK_LAYOUT_BASE if menu_name == 't25' else M.T28_LAYOUT_BASE}, {idx}])",
           "menu": [m["label"] for m in menu], "dropped": dropped, **dense,
           "resim_s": round(t_resim, 3), "total_s": round(time.time() - t0, 3), "pools": pools}
    num = [key for key in dense if key.endswith(("maxdiff", "relmax", "maxdiff_hz"))]
    out["dense_pass"] = bool(dense["graph_ids_equal"] and dense["edge_index_equal"] and all(dense[key] <= TOL for key in num))
    out["pass"] = bool(out["dense_pass"] and all(p["pass"] for p in pools))
    chk.parent.mkdir(parents=True, exist_ok=True)
    chk.write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    return out


# ---------------------------------------------------------------- driver
def pick_names(pilot: int | None) -> list[str]:
    names = M.structures()
    if pilot:
        names = [n for g in C.NG_VALUES for n in [m for m in names if f"_Ng{g}_" in m][:pilot]]
    return names


def run_data(names: list[str], root: Path, workers: int, e14_check: str, menu_name: str = "t25") -> tuple[list[dict], float]:
    _check_root(root)
    todo = [n for n in names if not done(root, n)]
    print(f"structures {len(names)}, to do {len(todo)}, root {root}, workers {workers}, K {M.K}", flush=True)
    t0, batch = time.time(), 4 * workers
    for b in range(0, len(todo), batch):
        part = todo[b: b + batch]
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker) as ex:   # fresh pool per batch
            for r in ex.map(structure_job, [(n, str(root), e14_check, menu_name) for n in part]):
                if not r["pass"]:
                    print(f"  FAIL {r['sample']}", flush=True)
        el = time.time() - t0
        k = b + len(part)
        print(f"[{k:>5}/{len(todo)}] {el / 60:.1f} min, ~{el / k * (len(todo) - k) / 60:.1f} min left", flush=True)
    wall = time.time() - t0
    rows = [json.loads((root / "checks" / (Path(n).stem + ".json")).read_text(encoding="utf-8")) for n in names]
    return rows, wall


def summarise(rows: list[dict], tag: str, wall: float, workers: int, n_done_now: int) -> dict:
    flat = []
    for r in rows:
        for p in r["pools"]:
            flat.append({"sample": r["sample"], "Ng": r["Ng"], "n_nodes": r["n_nodes"], **{k: v for k, v in p.items()}})
    H.write_csv(M.RESULTS / f"{tag}_samples.csv", flat)
    dense_keys = [k for k in rows[0] if k.endswith(("maxdiff", "relmax", "maxdiff_hz")) and "resim" in k]
    sparse = [p for p in flat if p["family"] != "dense"]
    e14 = [p for p in flat if "e14_x_maxdiff" in p]
    layout_counts: dict = {}
    for p in flat:
        layout_counts.setdefault(p["layout"], [0] * M.K)[p["pool"]] += 1
    # cost: per structure, the worker time without the E14 identity check
    cpu = np.array([r["resim_s"] + sum(p["feat_s"] + p["write_s"] for p in r["pools"]) for r in rows])
    by_ng_bytes = {g: float(np.mean([p["bytes"] for p in flat if p["Ng"] == g])) for g in sorted({p["Ng"] for p in flat})}
    by_ng_cpu = {g: float(np.mean([c for c, r in zip(cpu, rows) if r["Ng"] == g])) for g in sorted({r["Ng"] for r in rows})}
    full = M.structures()
    full_ng = {g: sum(f"_Ng{g}_" in n for n in full) for g in C.NG_VALUES}
    full_cpu = sum(full_ng[g] * by_ng_cpu.get(g, float(np.mean(cpu))) for g in full_ng)
    full_bytes = sum(full_ng[g] * by_ng_bytes.get(g, 0.0) for g in full_ng) * M.K
    gates = {
        "tag": tag, "n_structures": len(rows), "n_samples": len(flat), "K": M.K,
        "layout_seed_base": M.MASK_LAYOUT_BASE, "record_base": M.REC_BASE,
        "dense_reproduction": {"pass": all(r["dense_pass"] for r in rows), "tol": TOL,
                               "graph_and_edges_equal": all(r["graph_ids_equal"] and r["edge_index_equal"] for r in rows),
                               "worst": {k: max(r[k] for r in rows) for k in dense_keys}},
        "labels_identical_to_T13": {"pass": all(not p["keys_not_identical"] for p in flat),
                                    "note": "every non-excitation key (labels, graph, params) byte-identical to the T13 sample, in every pool"},
        "key_set": all(p["same_key_set"] for p in flat),
        "dims": {"x (n, 400)": all(p["x_shape_ok"] for p in flat), "edge_attr_cpsd_full (E, 800)": all(p["edge_shape_ok"] for p in flat)},
        "finite": all(p["finite"] for p in flat),
        "x_rowmax": [min(p["x_rowmax_min"] for p in flat), max(p["x_rowmax_max"] for p in flat)],
        "edge_absmax": max(p["edge_absmax"] for p in flat),
        "unreached_nodes_max": max(p["unreached_nodes"] for p in flat),
        "reach_rms_min_over_sensor_mean_min": min(p["reach_rms_min_over_sensor_mean"] for p in flat),
        "sensor_rows_vs_dense_maxdiff": max((p["sensor_rows_vs_dense_maxdiff"] for p in sparse), default=None),
        "dense_pool_entries_x_vs_T13_maxdiff": max((p["x_vs_dense_maxdiff"] for p in flat if p["family"] == "dense"), default=None),
        "sparse_x_vs_dense_maxdiff_median": float(np.median([p["x_vs_dense_maxdiff"] for p in sparse])) if sparse else None,
        "e14_identity": {"n_checked": len(e14), "x_maxdiff": max((p["e14_x_maxdiff"] for p in e14), default=None),
                         "edge_maxdiff": max((p["e14_edge_maxdiff"] for p in e14), default=None)},
        "layout_counts_per_pool": dict(sorted(layout_counts.items())),
        "dropped_menu_entries": sorted({f"Ng{r['Ng']}:{d['label']}:{d['reason'].split(':')[0]}" for r in rows for d in r["dropped"]}),
        "timing": {"resim_s_mean": float(np.mean([r["resim_s"] for r in rows])),
                   "sparse_layout_feat_s_mean": float(np.mean([p["feat_s"] for p in sparse])) if sparse else None,
                   "sparse_layout_feat_s_by_Ng": {g: float(np.mean([p["feat_s"] for p in sparse if p["Ng"] == g]))
                                                  for g in sorted({p["Ng"] for p in sparse})},
                   "write_s_mean": float(np.mean([p["write_s"] for p in flat])),
                   "worker_s_per_structure_mean": float(np.mean(cpu)), "worker_s_per_structure_by_Ng": by_ng_cpu,
                   "e14_check_s_mean": float(np.mean([p["e14_check_s"] for p in e14])) if e14 else None,
                   "this_run_wall_s": round(wall, 1), "this_run_workers": workers, "this_run_structures_done": n_done_now},
        "disk": {"bytes_per_sample_by_Ng": by_ng_bytes, "bytes_mean": float(np.mean([p["bytes"] for p in flat]))},
        "full_run_extrapolation": {"structures": len(full), "per_Ng": full_ng, "samples": len(full) * M.K,
                                   "worker_cpu_h": round(full_cpu / 3600, 2),
                                   "wall_h_6_workers_ideal": round(full_cpu / 6 / 3600, 2),
                                   "disk_GB": round(full_bytes / 1e9, 2)},
    }
    gates["pass"] = bool(gates["dense_reproduction"]["pass"] and gates["labels_identical_to_T13"]["pass"]
                         and gates["key_set"] and all(gates["dims"].values()) and gates["finite"]
                         and all(p["pass"] for p in flat))
    if M.RESULTS == M.T28_RESULTS:
        gates["layout_seed_base"] = M.T28_LAYOUT_BASE
        gates["dropped_by_Ng_level"] = {str(g): {str(k): {
            "unbuildable": sum(d["label"] == f"outer_n{k:02d}" and d["reason"].startswith("unbuildable")
                               for r in rows if r["Ng"] == g for d in r["dropped"]),
            "duplicate": sum(d["label"] == f"outer_n{k:02d}" and d["reason"].startswith("same nodes")
                             for r in rows if r["Ng"] == g for d in r["dropped"])} for k in range(1, 9)}
            for g in C.NG_VALUES}
        gates["menu_below_K"] = sum(len(r["menu"]) < M.K for r in rows)
    H.write_json(M.RESULTS / f"{tag}_gates.json", gates)
    return gates


def run_load(names: list[str], root: Path, tag: str) -> dict:
    import torch
    torch.set_num_threads(2)
    import EdgeGATConv_Modal_GNN as eg
    import records as R

    t0 = time.time()
    ds_kw = dict(edge_feature_mode="cpsd_full_orient", shape_target_mode="signed", expected_n_modes=4)
    load_dir = root / "load_check"
    load_dir.mkdir(parents=True, exist_ok=True)
    draws = load_dir / "variant_draws.csv"
    if draws.exists():
        draws.unlink()
    paths0 = [M.pool_dir(root, 0) / n for n in names]
    vs = R.build_variant_set(eg.Phase2AEdgeDataset, paths0, M.pool_dirs(root), run_dir=load_dir, start_epoch=0, **ds_kw)
    ref = eg.Phase2AEdgeDataset([M.SRC_DIR / n for n in names], **ds_kw)
    t_load = time.time() - t0
    labels_equal = bool(torch.equal(vs.labels, ref.labels))
    graph_ok, orient_ok, x_differs, dense_x_equal = True, True, 0, True
    for k, s in enumerate(vs.sets):
        for g, gr, n in zip(s.graphs, ref.graphs, names):
            ea, eb = g.edges(), gr.edges()
            graph_ok &= bool(torch.equal(ea[0], eb[0]) and torch.equal(ea[1], eb[1])
                             and torch.equal(g.ndata["y"], gr.ndata["y"])
                             and torch.equal(g.ndata["graph_node_id"], gr.ndata["graph_node_id"]))
            orient_ok &= bool(torch.equal(g.edata["edge_x"][:, 800:], gr.edata["edge_x"][:, 800:]))
            is_dense = str(np.load(M.pool_dir(root, k) / n)["mask_layout"]) == "dense"
            same_x = bool(torch.equal(g.ndata["x"], gr.ndata["x"]))
            if is_dense:
                dense_x_equal &= same_x and bool(torch.equal(g.edata["edge_x"], gr.edata["edge_x"]))
            else:
                x_differs += int(not same_x)
    n_sparse = sum(str(np.load(M.pool_dir(root, k) / n)["mask_layout"]) != "dense" for k in range(M.K) for n in names)
    loader = R.EpochLoader(vs, batch_size=16, shuffle=True, drop_last=False)
    nb, ng, finite = 0, 0, True
    for bg, y in loader:
        nb += 1
        ng += int(bg.batch_size)
        finite &= bool(torch.isfinite(bg.ndata["x"]).all() and torch.isfinite(bg.edata["edge_x"]).all() and torch.isfinite(y).all())
    out = {"tag": tag, "n_structures": len(names), "pools": [str(p) for p in M.pool_dirs(root)],
           "dataset": "EdgeGATConv_Modal_GNN.Phase2AEdgeDataset via records.build_variant_set (fr_train's EdgeGAT path)",
           "edge_feature_mode": "cpsd_full_orient", "node_feat_dim": vs.node_feat_dim, "edge_feat_dim": vs.edge_feat_dim,
           "freq_labels_equal_T13": labels_equal, "graphs_node_labels_ids_equal_T13_all_pools": graph_ok,
           "orientation_columns_equal_T13_all_pools": orient_ok,
           "dense_entries_inputs_equal_T13": dense_x_equal,
           "sparse_entries_x_differs_from_T13": f"{x_differs}/{n_sparse}",
           "epoch0_batches": nb, "epoch0_graphs": ng, "batches_finite": finite,
           "draws_csv": str(draws), "load_s": round(t_load, 1), "total_s": round(time.time() - t0, 1)}
    out["pass"] = bool(vs.node_feat_dim == 400 and vs.edge_feat_dim == 802 and labels_equal and graph_ok and orient_ok
                       and dense_x_equal and x_differs == n_sparse and ng == len(names) and finite)
    H.write_json(M.RESULTS / f"{tag}_load_check.json", out)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=("data", "load", "summary"), required=True)
    ap.add_argument("--menu", choices=("t25", "t28outer"), default="t25")
    ap.add_argument("--pilot", type=int, default=None, help="first P structures per Ng of the N2000 union -> data/T25_mask_pilot")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--e14-check", choices=("all", "first", "none"), default=None,
                    help="compare with E14's propagated_inputs: every sparse layout (pilot default) or the first per structure (full default)")
    args = ap.parse_args()
    if args.workers > 6:
        raise SystemExit("at most 6 worker processes")
    if args.menu == "t28outer":
        M.RESULTS = M.T28_RESULTS
    root = (M.T28_PILOT_ROOT if args.pilot else M.T28_DATA_ROOT) if args.menu == "t28outer" else (M.PILOT_ROOT if args.pilot else M.DATA_ROOT)
    tag = "pilot" if args.pilot else "full"
    e14 = args.e14_check or ("all" if args.pilot else "first")
    names = pick_names(args.pilot)
    M.RESULTS.mkdir(parents=True, exist_ok=True)
    if args.part in ("data", "summary"):
        if args.part == "data":
            n_todo = sum(not done(root, n) for n in names)
            rows, wall = run_data(names, root, args.workers, e14, args.menu)
        else:
            n_todo, wall = 0, 0.0
            rows = [json.loads((root / "checks" / (Path(n).stem + ".json")).read_text(encoding="utf-8")) for n in names]
        g = summarise(rows, tag, wall, args.workers, n_todo)
        print(json.dumps({k: g[k] for k in ("pass", "dense_reproduction", "labels_identical_to_T13", "dims", "finite",
                                            "x_rowmax", "edge_absmax", "unreached_nodes_max", "sensor_rows_vs_dense_maxdiff",
                                            "e14_identity", "timing", "disk", "full_run_extrapolation")},
                         indent=1, default=float))
        return 0 if g["pass"] else 1
    out = run_load(names, root, tag)
    print(json.dumps(out, indent=1, default=float))
    return 0 if out["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
