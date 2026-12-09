"""T22 step 2 - simulate the N = 600 split and the paper's test structures under the transformed support excitation.

    python tools/run_stage.py pipeline/y_prepare.py --check
    python tools/run_stage.py pipeline/y_prepare.py --run [--workers 16]

One job per structure: re-solve it once (v_common.solve), then simulate every record its role needs (y_common.SETS):
  600 training + validation structures (N600 lists)   noise_trainval (ALPHA_s 0.2), mixed_trainval (2 records)
  500 paper test structures                           test_T30, test_noise_a020/a050/a100 (absolute ALPHA
                                                      0.2 / 0.5 / 1.0), test_col1/2,
                                                      test_nb, test_rho05/09/10                   (10 records)
Each written sample is the paper population's file with k_common's five excitation keys replaced (as T11, T13, T17,
T20); read back and compared with the stored file (labels, graph, matcher record, parameters: every other key
byte-identical).  A per-structure check file (data/T22/checks/) records every draw (mixed arm: alpha, rho, narrowband
on/off and centre) and the diagnostics.  Resumable: finished structures are skipped.

--check (results/T22_excitation_study/prepare_check.json), eight training and eight test structures (two per Ng):
  off        every option off: v_common.simulate under the stored record's seed reproduces T11 trainval_varexc /
             paper_varexc to 1e-5 (x_psd, row scale, the three edge arrays: the FE re-solve reproduces to ~1e-7);
             the white input draws are bit-equal to the library's and a pass-through `shape` changes nothing
  inputs     every set: the white draws underneath are the base record's (bit-equal); achieved colour slope, mean
             inter-support correlation, narrowband centre and power fraction, RMS preserved, achieved noise / in-band RMS
  graphs     labels, graph and parameters of the written file byte-identical to the stored sample; arrays finite;
             x_psd rows peak at 1
  differ     every pair of record sets (and each against the base record) differs
--run: writes data/T22/<set>/samples, data/T22/checks and results/T22_excitation_study/prepare_summary.json.
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from itertools import combinations  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

import y_common as Y  # noqa: E402

V, K, H, C = Y.V, Y.K, Y.H, Y.C
CHECK_TOL = 1e-5
CHECK_ALPHA = 1.0     # noise level used by --check while no ALPHA_s has been fitted (the gate tests the mechanism)


def keys_for(role: str) -> list[str]:
    return list(Y.TRAINVAL_SETS if role == "trainval" else Y.TEST_SETS)


def write_sample(st: dict, feats: dict, dst: Path) -> dict:
    """Write the paper population's sample with the five excitation keys replaced; read it back and compare."""
    payload = dict(st)
    for k in H.EXC_KEYS:
        new = np.asarray(feats[k]).astype(st[k].dtype, copy=False)
        if new.shape != st[k].shape:
            raise RuntimeError(f"{dst.name}: {k} shape {new.shape} != stored {st[k].shape}")
        payload[k] = new
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".tmp")
    with tmp.open("wb") as fh:
        np.savez(fh, **payload)
    os.replace(tmp, dst)
    with np.load(dst, allow_pickle=False) as d:
        back = {k: d[k] for k in d.files}
    same = set(back) == set(st) and all(back[k].dtype == st[k].dtype and back[k].shape == st[k].shape
                                        for k in st) and all(np.array_equal(back[k], st[k]) for k in st
                                                             if k not in H.EXC_KEYS)
    exc_back = all(np.array_equal(back[k], payload[k]) for k in H.EXC_KEYS)
    return {"others_identical": bool(same), "exc_roundtrip": bool(exc_back)}


def record_row(key: str, diag: dict, feats: dict, wr: dict) -> dict:
    x, e = feats["x_psd"], feats["edge_attr_cpsd_full"]
    return {"set": key, "draws": diag["draws"], "noise_rel_achieved": diag.get("noise_rel_achieved"),
            "input_rms_ratio_min": diag.get("input_rms_ratio_min"), "input_rms_ratio_max": diag.get("input_rms_ratio_max"),
            "x_rowmax_min": float(np.abs(x).max(1).min()), "x_rowmax_max": float(np.abs(x).max(1).max()),
            "finite": bool(all(np.isfinite(v).all() for v in feats.values())), "edge_absmax": float(np.abs(e).max()),
            **wr}


def job(task: tuple) -> dict:
    name, role = task
    keys = keys_for(role)
    dsts = [Y.sdir(k) / name for k in keys]
    chk = Y.CHECKS / (Path(name).stem + ".json")
    if chk.exists() and all(d.exists() for d in dsts):
        return json.loads(chk.read_text(encoding="utf-8"))
    t0 = time.time()
    al = Y.alpha_s()
    S = V.solve(C.POP_BROADBAND / name)
    if not S["graph_equal"]:
        raise RuntimeError(f"{name}: re-solved graph differs from the stored one")
    idx = K.sample_index(name)
    recs = []
    for key, dst in zip(keys, dsts):
        spec = Y.record_spec(key, idx, al)
        a3, diag = Y.simulate_record(S, spec)
        feats = V.features(S, a3)
        recs.append(record_row(key, diag, feats, write_sample(S["st"], feats, dst)))
    out = {"sample": name, "role": role, "Ng": int(S["st"]["Ng"]), "sample_index": idx, "graph_equal": S["graph_equal"],
           "alpha_s": al, "records": recs, "seconds": round(time.time() - t0, 1)}
    Y.CHECKS.mkdir(parents=True, exist_ok=True)
    chk.write_text(json.dumps(out), encoding="utf-8")
    return out


# ------------------------------------------------------------------------------------------------- --check
def _nb_estimate(P: np.ndarray, f: np.ndarray, fc: float, dt: float) -> tuple[float, float]:
    """(power fraction, centre) from an averaged Welch PSD: P ~ A + B g(f), g the Welch PSD (same window) of an
    independent narrowband template at fc, normalised to unit mean; p = B / (A + B).  Centre: argmax of P."""
    from scipy.signal import welch

    nt = 12000
    w = np.random.default_rng(np.random.SeedSequence([20261299, 0])).standard_normal((64, nt))
    tpl = Y.narrowband(w, fc, dt, np.ones((64, 1)))
    ft, G = welch(tpl, fs=1.0 / dt, window="hamming", nperseg=2048, noverlap=1024, axis=1)
    g = G.mean(0)
    g = g / g.mean()
    m = (f > 0.3) & (f < 99.7)
    A = np.stack([np.ones(m.sum()), g[m]], 1)
    coef = np.linalg.lstsq(A, P[m], rcond=None)[0]
    return float(coef[1] / coef.sum()), float(f[np.argmax(P)])


def check_job(task: tuple) -> dict:
    """One structure: the all-off gate against the stored record (when `stored` is given) and every set of its role."""
    import simulate_uniform_inertial_u3_white_noise as SIM
    import h_prepare as HP
    from grid_modal_Kinematic_MPC import build_influence_matrix

    name, role, stored_dir, base, al = task
    t0 = time.time()
    S = V.solve(C.POP_BROADBAND / name)
    idx = K.sample_index(name)
    st = S["st"]
    ref = HP._load(Path(stored_dir) / name)
    fs = float(SIM.FS)
    out = {"sample": name, "role": role, "Ng": int(st["Ng"]), "graph_equal": S["graph_equal"]}
    # --- off: every option off
    seed = Y.seq(base, idx)
    a_off, _ = V.simulate(S, "supports", seed)
    f = V.features(S, a_off)
    out["off"] = {"x_psd_maxdiff": float(np.abs(f["x_psd"] - ref["x_psd"]).max()),
                  "x_psd_row_scale_maxrel": float((np.abs(f["x_psd_row_scale"] - ref["x_psd_row_scale"])
                                                   / np.maximum(1.0, np.abs(ref["x_psd_row_scale"]))).max()),
                  **{f"{k}_maxdiff": float(np.abs(f[k].astype(np.float64) - ref[k].astype(np.float64)).max())
                     for k in ("edge_attr_cpsd", "edge_attr_cpsd_resonance", "edge_attr_cpsd_full")}}
    # white draws bit-equal to the library's, and a pass-through shape changes nothing
    sup_nodes = SIM._resolve_support_nodes(S["model"])
    R, imap = build_influence_matrix(S["model"], sup_nodes, [1, 2, 3])
    nt60 = int(round(60.0 / float(SIM.DT)))
    white60 = float(SIM.SIGMA_AG_MMPS2) * np.random.default_rng(seed).standard_normal((int(R.shape[1]), nt60))
    seen = {}

    def tap(ag, imap_, nt):
        seen["ag"] = ag.copy()
        return ag, {}

    a_pass, _ = V.simulate(S, "supports", seed, shape=tap)
    out["off"]["white_bit_equal"] = bool(np.array_equal(seen["ag"], white60))
    out["off"]["passthrough_bit_equal"] = bool(np.array_equal(a_pass, a_off))
    # --- every set of the role
    xs = {"base": f["x_psd"], "base_edge": f["edge_attr_cpsd_full"]}
    sets = {}
    for key in keys_for(role):
        spec = Y.record_spec(key, idx, al)
        cap = {}
        shape = Y.make_shape(spec["col"], spec["nb_p"], spec["rho"], spec["nb_seed"], spec["c_seed"])

        def tap2(ag, imap_, nt, _shape=shape, _cap=cap):
            _cap["in"] = ag.copy()
            if _shape is None:
                _cap["out"] = ag
                return ag, {}
            o, d = _shape(ag, imap_, nt)
            _cap["out"] = o
            return o, d

        a3, diag = V.simulate(S, "supports", spec["seed"], spec["alpha"], spec["t_total"], shape=tap2,
                              noise_seed=spec["noise_seed"])
        feats = V.features(S, a3)
        nt = int(round(spec["t_total"] / float(SIM.DT)))
        white = float(SIM.SIGMA_AG_MMPS2) * np.random.default_rng(spec["seed"]).standard_normal((int(R.shape[1]), nt))
        ist = Y.input_stats(cap["out"], np.asarray(imap), fs)
        r = {"white_under_bit_equal": bool(np.array_equal(cap["in"], white)), "slope": ist["slope"],
             "corr_mean": ist["corr_mean"], "psd_peak_hz": ist["psd_peak_hz"], "spec": {k: spec[k] for k in ("col", "nb_p", "rho", "alpha")},
             "rms_ratio_min": float((np.sqrt((cap["out"] ** 2).mean(1)) / np.sqrt((cap["in"] ** 2).mean(1))).min()),
             "rms_ratio_max": float((np.sqrt((cap["out"] ** 2).mean(1)) / np.sqrt((cap["in"] ** 2).mean(1))).max()),
             "noise_rel_achieved": diag.get("noise_rel_achieved"), "draws": spec["draws"],
             "x_rowmax_min": float(np.abs(feats["x_psd"]).max(1).min()), "x_rowmax_max": float(np.abs(feats["x_psd"]).max(1).max()),
             "finite": bool(all(np.isfinite(v).all() for v in feats.values()))}
        if spec["nb_p"] and not spec["rho"] and not spec["col"]:
            r["nb_p_hat"], r["nb_peak_hz"] = _nb_estimate(ist["P"], ist["f"], diag["nb_centre_hz"], float(SIM.DT))
            r["nb_centre_hz"] = diag["nb_centre_hz"]
        with tempfile.TemporaryDirectory() as td:
            r["write"] = write_sample(st, feats, Path(td) / name)
        sets[key] = r
        xs[key] = feats["x_psd"]
        xs[key + "_edge"] = feats["edge_attr_cpsd_full"]
    out["sets"] = sets
    keys = ["base"] + keys_for(role)
    out["pair_min"] = float(min(np.abs(xs[a] - xs[b]).max() for a, b in combinations(keys, 2)))
    out["pair_min_edge"] = float(min(np.abs(xs[a + "_edge"] - xs[b + "_edge"]).max() for a, b in combinations(keys, 2)))
    out["seconds"] = round(time.time() - t0, 1)
    return out


def batched(fn, tasks: list, workers: int, per_batch: int, chunksize: int) -> list:
    """fn over tasks, in order, one fresh process pool per batch (never max_tasks_per_child: see README, Running notes)."""
    out = []
    for b in range(0, len(tasks), per_batch):
        with ProcessPoolExecutor(max_workers=workers) as ex:
            out += list(ex.map(fn, tasks[b:b + per_batch], chunksize=chunksize))
    return out


def _gates(rows: list[dict], alpha_used: float, fitted: bool) -> dict:
    sets = [(r["Ng"], k, s) for r in rows for k, s in r["sets"].items()]
    g = {}
    g["off_reproduces_stored"] = {
        "x_psd_max": max(r["off"]["x_psd_maxdiff"] for r in rows),
        "x_psd_row_scale_maxrel": max(r["off"]["x_psd_row_scale_maxrel"] for r in rows),
        "edge_full_max": max(r["off"]["edge_attr_cpsd_full_maxdiff"] for r in rows),
        "edge_cpsd_max": max(r["off"]["edge_attr_cpsd_maxdiff"] for r in rows),
        "edge_resonance_max": max(r["off"]["edge_attr_cpsd_resonance_maxdiff"] for r in rows)}
    g["off_reproduces_stored"]["pass"] = bool(
        g["off_reproduces_stored"]["x_psd_max"] < CHECK_TOL and g["off_reproduces_stored"]["x_psd_row_scale_maxrel"] < CHECK_TOL
        and max(v for k, v in g["off_reproduces_stored"].items() if k.startswith("edge")) < CHECK_TOL)
    g["white_bit_equal"] = {"pass": all(r["off"]["white_bit_equal"] and r["off"]["passthrough_bit_equal"] for r in rows)
                            and all(s["white_under_bit_equal"] for _, _, s in sets)}

    def err(sel, field, target):
        v = [abs(s[field] - target(s)) for _, k, s in sets if sel(k)]
        return max(v) if v else None

    inp = {"colour_slope_abs_err": {k: err(lambda kk, k=k: kk == k, "slope", lambda s: -s["spec"]["col"])
                                    for k in ("test_col1", "test_col2")},
           "white_slope_abs_err": err(lambda k: k == "test_T30" or k.startswith("test_noise") or k == "noise_trainval",
                                      "slope", lambda s: 0.0),
           "corr_abs_err": {k: err(lambda kk, k=k: kk == k, "corr_mean", lambda s: s["spec"]["rho"])
                            for k in ("test_rho05", "test_rho09", "test_rho10")},
           "uncorrelated_abs": err(lambda k: k in ("test_T30", "test_col1", "test_col2", "test_nb"), "corr_mean", lambda s: 0.0)}
    nb = [(s["nb_p_hat"], s["spec"]["nb_p"], s["nb_peak_hz"], s["nb_centre_hz"]) for _, k, s in sets if k == "test_nb"]
    inp["nb_p_hat_abs_err_max"] = max(abs(a - b) for a, b, _, _ in nb) if nb else None
    inp["nb_centre_abs_err_hz_max"] = max(abs(c - d) for _, _, c, d in nb) if nb else None
    inp["rms_ratio_range"] = [min(s["rms_ratio_min"] for _, _, s in sets), max(s["rms_ratio_max"] for _, _, s in sets)]
    ns = [(s["noise_rel_achieved"], s["spec"]["alpha"]) for _, k, s in sets if s["spec"]["alpha"]]
    inp["noise_rel_err_max"] = max(abs(a / b - 1) for a, b in ns) if ns else None
    inp["tolerances"] = {"colour_slope": 0.05, "corr": 0.03, "uncorrelated": 0.06, "white_slope": 0.05, "nb_p_hat": 0.05, "nb_centre_hz": 0.15,
                         "rms": 1e-9, "noise_rel": 1e-2}
    t = inp["tolerances"]
    inp["pass"] = bool(all(v < t["colour_slope"] for v in inp["colour_slope_abs_err"].values())
                       and all(v < t["corr"] for v in inp["corr_abs_err"].values())
                       and inp["uncorrelated_abs"] < t["uncorrelated"] and inp["white_slope_abs_err"] < t["white_slope"]
                       and (inp["nb_p_hat_abs_err_max"] is None or inp["nb_p_hat_abs_err_max"] < t["nb_p_hat"])
                       and (inp["nb_centre_abs_err_hz_max"] is None or inp["nb_centre_abs_err_hz_max"] < t["nb_centre_hz"])
                       and abs(inp["rms_ratio_range"][0] - 1) < t["rms"] and abs(inp["rms_ratio_range"][1] - 1) < t["rms"]
                       and (inp["noise_rel_err_max"] is None or inp["noise_rel_err_max"] < t["noise_rel"]))
    g["achieved_inputs"] = inp
    g["labels_graphs_identical"] = {"pass": all(s["write"]["others_identical"] and s["write"]["exc_roundtrip"] for _, _, s in sets)
                                    and all(r["graph_equal"] for r in rows)}
    g["finite_rows_peak_at_1"] = {"pass": all(s["finite"] and abs(s["x_rowmax_min"] - 1) < 1e-12 and abs(s["x_rowmax_max"] - 1) < 1e-12
                                              for _, _, s in sets)}
    g["records_differ"] = {"min_max_abs_x_psd_between_any_two_sets": min(r["pair_min"] for r in rows),
                           "min_max_abs_edge_between_any_two_sets": min(r["pair_min_edge"] for r in rows),
                           "pass": min(r["pair_min"] for r in rows) > 1e-3 and min(r["pair_min_edge"] for r in rows) > 1e-3}
    g["noise_alpha"] = {"alpha_used": alpha_used, "fitted": fitted}
    g["pass"] = all(v["pass"] for k, v in g.items() if k != "noise_alpha")
    return g


def main() -> int:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--check", action="store_true")
    g.add_argument("--run", action="store_true")
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    Y.T22_RESULTS.mkdir(parents=True, exist_ok=True)
    tv, te = Y.lists("trainval"), Y.lists("test")
    if a.check:
        try:
            al, fitted = Y.alpha_s(), True
        except (RuntimeError, FileNotFoundError):
            al, fitted = CHECK_ALPHA, False
        tasks = []
        for names, role, sd, base in ((tv, "trainval", Y.H.TRAINVAL_DIR, Y.TRAIN_BASE), (te, "test", Y.H.TEST_DIR, Y.TEST_BASE)):
            for ng in (2, 3, 4, 5):
                tasks += [(n, role, str(sd), base, al) for n in names if f"_Ng{ng}_" in n and (sd / n).exists()][:2]
        rows = batched(check_job, tasks, 8, per_batch=16, chunksize=1)
        gates = _gates(rows, al, fitted)
        secs = {r["role"]: r["seconds"] for r in rows}
        mean_s = {role: float(np.mean([r["seconds"] for r in rows if r["role"] == role])) for role in ("trainval", "test")}
        est = (len(tv) * mean_s["trainval"] + len(te) * mean_s["test"]) / 16 / 3600
        out = {"alpha_s": al, "alpha_s_fitted": fitted, "gates": gates, "mean_seconds_per_structure": mean_s,
               "est_hours_16_workers": round(est, 2), "rows": rows}
        K.write_json(Y.T22_RESULTS / "prepare_check.json", out)
        print(json.dumps({k: v for k, v in out.items() if k != "rows"}, indent=1))
        return 0 if gates["pass"] else 1
    chk = json.loads((Y.T22_RESULTS / "prepare_check.json").read_text(encoding="utf-8"))
    if not chk["gates"]["pass"] or not chk["alpha_s_fitted"]:
        raise SystemExit("prepare_check.json does not pass with a fitted alpha_s")
    if abs(chk["alpha_s"] - Y.alpha_s()) > 0:
        raise SystemExit("alpha_s changed since --check; re-run it")
    tasks = [(n, "trainval") for n in tv] + [(n, "test") for n in te]
    t0 = time.time()
    rows = []
    for b in range(0, len(tasks), 50 * a.workers):
        rows += batched(job, tasks[b:b + 50 * a.workers], a.workers, per_batch=50 * a.workers, chunksize=4)
        print(f"[prepare] {len(rows)}/{len(tasks)}  {time.time() - t0:.0f} s", flush=True)
    counts = {}
    for r in rows:
        for rec in r["records"]:
            counts[rec["set"]] = counts.get(rec["set"], 0) + 1
    expect = {k: len(tv if v["role"] == "trainval" else te) for k, v in Y.SETS.items()}
    recs = [rec for r in rows for rec in r["records"]]
    mixed = [rec["draws"] for rec in recs if rec["set"] == "mixed_trainval"]
    noise_err = max(abs(rec["noise_rel_achieved"] / rec["draws"]["alpha_noise"] - 1) for rec in recs if rec.get("noise_rel_achieved"))
    summ = {"alpha_s": Y.alpha_s(), "counts": counts, "expected": expect, "records": len(recs), "wall_s": round(time.time() - t0, 1),
            "workers": a.workers, "graph_equal_all": all(r["graph_equal"] for r in rows),
            "labels_graphs_identical_all": all(rec["others_identical"] and rec["exc_roundtrip"] for rec in recs),
            "finite_all": all(rec["finite"] for rec in recs),
            "x_rowmax_range": [min(rec["x_rowmax_min"] for rec in recs), max(rec["x_rowmax_max"] for rec in recs)],
            "noise_rel_err_max": noise_err,
            "input_rms_ratio_range": [min(rec["input_rms_ratio_min"] for rec in recs if rec["input_rms_ratio_min"]),
                                      max(rec["input_rms_ratio_max"] for rec in recs if rec["input_rms_ratio_max"])],
            "mixed_arm_draws": {"n": len(mixed), "colour_alpha_mean": float(np.mean([d["colour_alpha"] for d in mixed])),
                                "rho_mean": float(np.mean([d["rho"] for d in mixed])),
                                "nb_on_fraction": float(np.mean([d["nb_on"] for d in mixed]))},
            "files_present": all((Y.sdir(rec["set"]) / r["sample"]).exists() for r in rows for rec in r["records"])}
    summ["pass"] = bool(counts == expect and summ["graph_equal_all"] and summ["labels_graphs_identical_all"]
                        and summ["finite_all"] and abs(summ["x_rowmax_range"][0] - 1) < 1e-12
                        and abs(summ["x_rowmax_range"][1] - 1) < 1e-12 and noise_err < 1e-2 and summ["files_present"])
    K.write_json(Y.T22_RESULTS / "prepare_summary.json", summ)
    print(json.dumps(summ, indent=1))
    return 0 if summ["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
