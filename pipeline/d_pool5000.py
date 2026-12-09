"""T25 (WP-B part 2) - the own-record pool for N = 5000: one record per structure, one consistent extension of T13.

    python tools/run_stage.py pipeline/d_pool5000.py --part gate  --workers 6
    python tools/run_stage.py pipeline/d_pool5000.py --part data  --workers 6      # resumable, ~3000 simulations
    python tools/run_stage.py pipeline/d_pool5000.py --part final --workers 6

U_5000 (the union of data/splits_v2/N5000_{train,val}.txt = data/splits's, nested) holds the 2000 structures of
data/T13/trainval_N2000 (own record each, base 20261125, 60 s, white uncorrelated support excitation,
`use_all_modes=True`) plus 3000 more.  The 3000 are simulated here with the SAME base 20261125 and the SAME
code path as T13 (k_prepare.data_job: h_common.resimulate_payload through k_common.resimulate at 60 s, the five
excitation keys h_common.EXC_KEYS replaced in the stored population sample, every other key copied), the
stream index being the global structure index: SeedSequence([20261125, structure_index]).  So the 5000 records
are one extension of the same stream family, and the first 2000 are the T13 files themselves.

--part gate   `make_payload` (the function --part data runs) is applied in memory to 6 T13 structures (2 from
              the 600 that T13 copied from T11, 4 simulated by T13, all four Ng) and compared with the stored
              T13 files: every excitation key and the re-solved labels agree to <= 1e-5.
--part data   the 3000 new samples -> data/T25_pool5000/samples/ (the same file names and format as T13; a
              .check.json per sample, as T13).  A fresh process pool per batch; resumable.
--part final  hard-links the 2000 T13 samples (and their .check.json) into the folder; checks: 5000 samples =
              U_5000, key set and every non-excitation key identical to the population, the 2000 linked files
              are T13's, re-simulation of a sample of the new ones, the fr_train dataset loader opens the
              folder, sha256 manifest; marks the new files read-only.
Output: results/T25_downstream/pool5000/{gates.json, manifest.tsv.gz, prepare_checks.csv}.
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import gzip  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
import stat  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import k_common as K  # noqa: E402
import h_prepare as HP  # noqa: E402  (_load, compare_to_stored)

H, C = K.H, K.C
TOL = 1e-5
BASE = H.TRAIN_EXC_BASE                       # 20261125, as T13's trainval_N2000
T_TOTAL = K.PAPER_T_TOTAL                     # 60 s
SPLITS_V2 = C.DATA / "splits_v2"
T13_SAMPLES = K.sdir("trainval_N2000")
POOL_DIR = C.DATA / "T25_pool5000"
POOL = POOL_DIR / "samples"
RES = C.REPO / "results" / "T25_downstream" / "pool5000"
GATES = RES / "gates.json"
BATCH = 300


def names_of(*lists: Path) -> list[str]:
    out: list[str] = []
    for lst in lists:
        out += K.read_list(lst)
    return out


def union(n: int) -> list[str]:
    return names_of(SPLITS_V2 / f"N{n}_train.txt", SPLITS_V2 / f"N{n}_val.txt")


def ng_of(name: str) -> int:
    return int(re.search(r"_Ng(\d)_", name).group(1))


def new_names() -> list[str]:
    u2000, u5000 = set(union(2000)), union(5000)
    return sorted((n for n in u5000 if n not in u2000), key=K.sample_index)


def load_json(p: Path) -> dict:
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def save_gates(key: str, val) -> dict:
    RES.mkdir(parents=True, exist_ok=True)
    g = load_json(GATES)
    g[key] = val
    g["pass"] = all(v.get("pass", True) for v in g.values() if isinstance(v, dict))
    K.write_json(GATES, g)
    return g


# ---------------------------------------------------------------- the code path (T13's data_job, one structure)
def make_payload(name: str) -> tuple[dict, dict, dict]:
    """(payload to write, re-simulation result, stored population sample) for one structure: base 20261125,
    stream index = the global structure index, 60 s.  k_prepare.data_job's non-copy branch."""
    src = C.POP_BROADBAND / name
    seed = K.exc_seed(BASE, K.sample_index(name))
    st = HP._load(src)
    res = K.resimulate(src, seed, T_TOTAL)
    payload = dict(st)
    for k in H.EXC_KEYS:
        new = np.asarray(res["features"][k]).astype(st[k].dtype, copy=False)
        if new.shape != st[k].shape:
            raise RuntimeError(f"{name}: {k} shape {new.shape} != stored {st[k].shape}")
        payload[k] = new
    return payload, res, st


def compare_payload(payload: dict, res: dict, ref: dict) -> dict:
    out = {"payload_" + k + "_maxdiff": HP._maxdiff(payload[k], ref[k]) for k in H.EXC_KEYS}
    out.update(HP.compare_to_stored(res, ref))
    num = [k for k in out if k.endswith(("maxdiff", "relmax", "maxdiff_hz"))]
    out["pass"] = bool(out["graph_ids_equal"] and out["edge_index_equal"] and all(out[k] <= TOL for k in num))
    return out


def resim_job(job: tuple) -> dict:
    """Re-simulate `name` with make_payload and compare with the stored sample in `folder`."""
    name, folder = job
    t0 = time.time()
    payload, res, _ = make_payload(name)
    ref = HP._load(Path(folder) / name)
    row = {"sample": name, "Ng": ng_of(name), "folder": str(folder), **compare_payload(payload, res, ref)}
    row["seconds"] = round(time.time() - t0, 2)
    return row


def data_job(name: str) -> dict:
    dst = POOL / name
    chk = POOL / (Path(name).stem + ".check.json")
    if dst.exists() and chk.exists():
        return json.loads(chk.read_text(encoding="utf-8"))
    t0 = time.time()
    payload, res, st = make_payload(name)
    tmp = dst.with_suffix(".tmp")
    with tmp.open("wb") as fh:
        np.savez(fh, **payload)
    os.replace(tmp, dst)
    back = HP._load(dst)
    copied = [k for k in st if k not in H.EXC_KEYS]
    not_identical = [k for k in copied if not (back[k].dtype == st[k].dtype and back[k].shape == st[k].shape
                                               and np.array_equal(back[k], st[k]))]
    x, e = back["x_psd"], back["edge_attr_cpsd_full"]
    cmp = HP.compare_to_stored(res, st)
    row = {"sample": name, "set": "T25_pool5000", "Ng": int(st["Ng"]), "sample_index": K.sample_index(name),
           "exc_seed": H.seed_repr(K.exc_seed(BASE, K.sample_index(name))), "t_total_s": T_TOTAL,
           "source": "simulated", "keys_total": len(st), "keys_copied_identical": len(copied) - len(not_identical),
           "keys_not_identical": ";".join(not_identical), "same_key_set": sorted(back) == sorted(st),
           "x_rowmax_min": float(np.abs(x).max(axis=1).min()), "x_rowmax_max": float(np.abs(x).max(axis=1).max()),
           "edge_absmax": float(np.abs(e).max()), "x_psd_diff_vs_paper": HP._maxdiff(x, st["x_psd"]),
           "t11_byte_identical": None, "record_samples": int(res["a3"].shape[1]),
           "graph_ids_equal": cmp["graph_ids_equal"], "edge_index_equal": cmp["edge_index_equal"],
           "label_freq_maxdiff_hz": cmp["label_freq_maxdiff_hz"],
           "label_shape_abs_maxdiff": cmp["label_shape_abs_maxdiff"]}
    row["seconds"] = round(time.time() - t0, 2)
    row["pass"] = bool(row["record_samples"] == int(round(T_TOTAL / 0.005)) and not not_identical
                       and row["same_key_set"] and row["graph_ids_equal"] and row["edge_index_equal"]
                       and row["label_freq_maxdiff_hz"] <= TOL and row["label_shape_abs_maxdiff"] <= TOL
                       and abs(row["x_rowmax_min"] - 1) <= 1e-9 and abs(row["x_rowmax_max"] - 1) <= 1e-9
                       and row["edge_absmax"] <= 1 + 1e-5 and row["x_psd_diff_vs_paper"] > 1e-3)
    chk.write_text(json.dumps(row, indent=1), encoding="utf-8")
    return row


# ---------------------------------------------------------------- parts
def part_gate(workers: int) -> int:
    t0 = time.time()
    t13 = names_of(K.TRAIN2000, K.VAL2000)
    n600 = set(names_of(K.TRAIN600, K.VAL600))
    from_t11 = [n for n in t13 if n in n600]
    own = [n for n in t13 if n not in n600]
    pick = []
    for g in (2, 5):
        pick.append([n for n in from_t11 if ng_of(n) == g][3])
    for g in C.NG_VALUES:
        pick.append([n for n in own if ng_of(n) == g][7])
    jobs = [(n, T13_SAMPLES) for n in pick]
    with ProcessPoolExecutor(max_workers=min(workers, len(jobs))) as ex:
        rows = list(ex.map(resim_job, jobs))
    K.write_csv(RES / "gate_resim_t13.csv", rows)
    num = [k for k in rows[0] if k.endswith(("maxdiff", "relmax", "maxdiff_hz"))]
    out = {"what": "make_payload (the --part data function) re-simulates 6 stored T13 samples in memory "
                   "(base 20261125, stream index = global structure index, 60 s)",
           "samples": pick, "n_from_T11_copy": sum(n in n600 for n in pick), "n_simulated_by_T13": sum(n not in n600 for n in pick),
           "worst": {k: max(r[k] for r in rows) for k in num}, "tol": TOL, "pass": all(r["pass"] for r in rows),
           "wall_s": round(time.time() - t0, 1)}
    g = save_gates("a_code_path_vs_T13", out)
    print(json.dumps(out, indent=1))
    print("GATE PASS" if out["pass"] else "GATE FAIL")
    return 0 if out["pass"] else 1


def part_data(workers: int, limit: int | None) -> int:
    g = load_json(GATES)
    if not g.get("a_code_path_vs_T13", {}).get("pass"):
        raise SystemExit("gates.json missing or failing: run --part gate first")
    t0 = time.time()
    POOL.mkdir(parents=True, exist_ok=True)
    names = new_names()
    assert len(names) == 3000, len(names)
    if limit:
        names = names[:limit]
    todo = [n for n in names if not ((POOL / n).exists() and (POOL / (Path(n).stem + ".check.json")).exists())]
    print(f"[data] {len(names)} new structures, {len(names) - len(todo)} already done, {len(todo)} to simulate", flush=True)
    # a fresh pool per batch (never max_tasks_per_child); partial rows are written after every batch
    fails = 0
    for b in range(0, len(todo), BATCH):
        with ProcessPoolExecutor(max_workers=workers) as ex:
            rows = list(ex.map(data_job, todo[b:b + BATCH], chunksize=2))
        fails += sum(not r["pass"] for r in rows)
        print(f"[data] {min(b + BATCH, len(todo))}/{len(todo)}  fails {fails}  {(time.time() - t0) / 60:.1f} min", flush=True)
    rows = []
    for n in names:
        chk = POOL / (Path(n).stem + ".check.json")
        if chk.exists():
            rows.append(json.loads(chk.read_text(encoding="utf-8")))
    K.write_csv(RES / "prepare_checks.csv", rows)
    summ = {"n": len(rows), "expected": len(names), "n_fail": sum(not r["pass"] for r in rows),
            "base": BASE, "t_total_s": T_TOTAL,
            "worst_label_freq_maxdiff_hz": max(float(r["label_freq_maxdiff_hz"]) for r in rows),
            "worst_label_shape_abs_maxdiff": max(float(r["label_shape_abs_maxdiff"]) for r in rows),
            "all_copied_keys_identical": all(not r["keys_not_identical"] for r in rows),
            "x_psd_diff_vs_paper_min": min(float(r["x_psd_diff_vs_paper"]) for r in rows),
            "seconds_per_structure_median": float(np.median([float(r["seconds"]) for r in rows])),
            "workers": workers, "wall_min_this_run": round((time.time() - t0) / 60, 2)}
    summ["pass"] = bool(summ["n"] == summ["expected"] and summ["n_fail"] == 0)
    save_gates("b_data", summ)
    print(json.dumps(summ, indent=1))
    return 0 if summ["pass"] else 1


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with Path(p).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def file_job(name: str) -> dict:
    """Per-file consistency with the population (keys, every non-excitation key identical) + hash."""
    f, src = POOL / name, C.POP_BROADBAND / name
    st, d = HP._load(src), HP._load(f)
    copied = [k for k in st if k not in H.EXC_KEYS]
    bad = [k for k in copied if not (d[k].dtype == st[k].dtype and d[k].shape == st[k].shape and np.array_equal(d[k], st[k]))]
    x, e = d["x_psd"], d["edge_attr_cpsd_full"]
    linked = (T13_SAMPLES / name).exists() and os.path.samefile(f, T13_SAMPLES / name)
    return {"sample": name, "Ng": int(st["Ng"]), "Ng_from_name": ng_of(name), "source": "T13 link" if linked else "new",
            "same_key_set": sorted(d) == sorted(st), "keys_not_identical": ";".join(bad),
            "x_rowmax_ok": bool(abs(np.abs(x).max(axis=1).min() - 1) <= 1e-9 and abs(np.abs(x).max(axis=1).max() - 1) <= 1e-9),
            "edge_absmax_ok": bool(np.abs(e).max() <= 1 + 1e-5),
            "x_psd_differs_from_paper": bool(HP._maxdiff(x, st["x_psd"]) > 1e-3),
            "finite": bool(np.isfinite(x).all() and np.isfinite(e).all()),
            "bytes": f.stat().st_size, "sha256": sha256(f)}


def part_final(workers: int) -> int:
    t0 = time.time()
    g0 = load_json(GATES)
    if not g0.get("b_data", {}).get("pass"):
        raise SystemExit("--part data has not passed")
    u2000, u5000 = union(2000), union(5000)
    assert len(u2000) == 2000 and len(u5000) == 5000
    # 1. hard-link the T13 samples (and their check files) into the folder
    linked = 0
    for n in u2000:
        for nm in (n, Path(n).stem + ".check.json"):
            dst, src = POOL / nm, T13_SAMPLES / nm
            if not dst.exists():
                os.link(src, dst)
                linked += 1
    present = sorted(p.name for p in POOL.glob("*.npz"))
    # 2. per-file checks + hashes
    with ProcessPoolExecutor(max_workers=workers) as ex:
        rows = list(ex.map(file_job, sorted(u5000), chunksize=8))
    ng_pop = {n: int(HP._load(C.POP_BROADBAND / n)["Ng"]) for n in u5000[:0]}
    npz_set, union_set = set(present), set(u5000)
    t13_check_ok = all(r["source"] == "T13 link" for r in rows if r["sample"] in set(u2000))
    with gzip.open(RES / "manifest.tsv.gz", "wt", encoding="utf-8", newline="") as fh:
        fh.write("sample\tbytes\tsha256\tsource\n")
        for r in rows:
            fh.write(f"{r['sample']}\t{r['bytes']}\t{r['sha256']}\t{r['source']}\n")
    out_a = {
        "n_npz_in_folder": len(present), "n_expected": 5000, "names_equal_U5000": npz_set == union_set,
        "n_from_T13_link": sum(r["source"] == "T13 link" for r in rows), "n_new": sum(r["source"] == "new" for r in rows),
        "T13_files_are_hard_links": t13_check_ok, "n_links_made_this_run": linked,
        "all_same_key_set": all(r["same_key_set"] for r in rows),
        "all_non_excitation_keys_identical_to_population": all(not r["keys_not_identical"] for r in rows),
        "Ng_label_matches_name": all(r["Ng"] == r["Ng_from_name"] for r in rows),
        "per_Ng": {str(k): sum(r["Ng"] == k for r in rows) for k in C.NG_VALUES},
        "all_x_rowmax_one": all(r["x_rowmax_ok"] for r in rows),
        "all_edge_absmax_le_1": all(r["edge_absmax_ok"] for r in rows),
        "all_excitation_features_differ_from_paper_record": all(r["x_psd_differs_from_paper"] for r in rows),
        "all_finite": all(r["finite"] for r in rows),
        "total_bytes": sum(r["bytes"] for r in rows), "new_bytes": sum(r["bytes"] for r in rows if r["source"] == "new"),
        "manifest": "results/T25_downstream/pool5000/manifest.tsv.gz (sample, bytes, sha256, source)"}
    out_a["pass"] = bool(out_a["n_npz_in_folder"] == 5000 and out_a["names_equal_U5000"] and out_a["n_from_T13_link"] == 2000
                         and out_a["n_new"] == 3000 and t13_check_ok and out_a["all_same_key_set"]
                         and out_a["all_non_excitation_keys_identical_to_population"] and out_a["Ng_label_matches_name"]
                         and all(v == 1250 for v in out_a["per_Ng"].values()) and out_a["all_x_rowmax_one"]
                         and out_a["all_edge_absmax_le_1"] and out_a["all_excitation_features_differ_from_paper_record"]
                         and out_a["all_finite"])
    save_gates("c_files", out_a)

    # 3. re-simulation of a sample of the new structures (12: three per Ng, spread over the index range)
    new = new_names()
    pick = []
    for g in C.NG_VALUES:
        ng_new = [n for n in new if ng_of(n) == g]
        pick += [ng_new[i] for i in (5, len(ng_new) // 2, len(ng_new) - 6)]
    with ProcessPoolExecutor(max_workers=min(workers, len(pick))) as ex:
        rs = list(ex.map(resim_job, [(n, POOL) for n in pick]))
    K.write_csv(RES / "gate_resim_new.csv", rs)
    num = [k for k in rs[0] if k.endswith(("maxdiff", "relmax", "maxdiff_hz"))]
    out_b = {"what": "12 new samples (3 per Ng) re-simulated in memory with make_payload and compared with the "
                     "written files", "samples": pick, "worst": {k: max(r[k] for r in rs) for k in num},
             "tol": TOL, "pass": all(r["pass"] for r in rs)}
    save_gates("d_resim_new_sample", out_b)

    # 4. fr_train can open the folder: manifests resolve against it; the dataset class loads samples in every edge mode
    import EdgeGATConv_Modal_GNN as eg
    import fr_train  # noqa: F401  (import only: the trainer's own resolve() is local, so it is repeated here)
    miss = {}
    for n in C.SWEEP_N:
        for role in ("train", "val"):
            lst = K.read_list(SPLITS_V2 / f"N{n}_{role}.txt")
            miss[f"N{n}_{role}"] = sum(not (POOL / nm).exists() for nm in lst)
    sample_paths = [POOL / n for n in (u5000[0], u5000[1999], u5000[2000], u5000[-1])]
    dims = {}
    for mode in ("cpsd_full", "geom_orient"):
        ds = eg.Phase2AEdgeDataset(sample_paths, edge_feature_mode=mode, shape_target_mode="signed",
                                   expected_n_modes=4)
        dims[mode] = {"n": len(ds.graphs), "node_feat_dim": ds.node_feat_dim, "edge_feat_dim": ds.edge_feat_dim}
    out_c = {"manifests_missing_files": miss, "dataset_loads": dims,
             "pass": bool(all(v == 0 for v in miss.values()) and dims["cpsd_full"]["n"] == 4
                          and dims["cpsd_full"]["node_feat_dim"] == 400 and dims["cpsd_full"]["edge_feat_dim"] == 800)}
    save_gates("e_fr_train_open", out_c)

    # 5. read-only
    g = load_json(GATES)
    if g["pass"]:
        n_ro = 0
        for p in POOL.iterdir():
            if p.suffix in (".npz", ".json") and os.access(p, os.W_OK):
                os.chmod(p, stat.S_IREAD)
                n_ro += 1
        save_gates("f_read_only", {"n_files_marked_read_only_this_run": n_ro,
                                   "all_read_only": not any(os.access(p, os.W_OK) for p in POOL.iterdir() if p.is_file()),
                                   "pass": True})
    g = load_json(GATES)
    g["wall_s_final"] = round(time.time() - t0, 1)
    K.write_json(GATES, g)
    print(json.dumps({k: (v.get("pass") if isinstance(v, dict) else v) for k, v in g.items()}, indent=1))
    print("POOL5000 PASS" if g["pass"] else "POOL5000 FAIL")
    return 0 if g["pass"] else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["gate", "data", "final"], required=True)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=None, help="first N new structures (smoke only)")
    args = ap.parse_args()
    if args.workers > 6:
        raise SystemExit("at most 6 workers")
    RES.mkdir(parents=True, exist_ok=True)
    if args.part == "gate":
        return part_gate(args.workers)
    if args.part == "data":
        return part_data(args.workers, args.limit)
    return part_final(args.workers)


if __name__ == "__main__":
    sys.exit(main())
