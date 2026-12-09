"""EC-29 (random layouts) - equal-budget sensor placement: RANDOM layouts at the same sensor counts as the structured ones.

    python tools/run_stage.py pipeline/d_ec29_random.py [--workers 4]            # full run (resumable)
    python tools/run_stage.py pipeline/d_ec29_random.py --gate  --per-ng 2       # reproduce d_sparse's outer_n4 / all_n2
    python tools/run_stage.py pipeline/d_ec29_random.py --pilot --per-ng 1       # timing pilot -> results/T25_downstream/_mock/

Everything but the layout is d_sparse's pipeline, by import (init_worker, the same re-simulated record: base 20261126,
SeedSequence([base, structure index]); S2.propagated_inputs = the production propagation operator; fr_edge_modes.edge_input;
D.node_input with the measured flag = 1 at the sensor nodes for the maskflag arm; S5.infer; D.mac).  Test set paper_varexc
only (the sealed T24 sets are refused).

Layouts: for each test structure (Ng girder lines) and each sensor count k of that Ng's equal-budget list, N_DRAWS = 20 sets of
k DISTINCT nodes drawn uniformly (no replacement) from the candidate set the structured layouts use: the nodes on any girder
line (|y - j dy| < CORNER_TOL_MM, 0 < x <= L + tol; E14 stage 3's station_nodes selection, every line).  RNG for one layout:
np.random.default_rng(SeedSequence([LAYOUT_BASE, structure index, k, draw])); the layout does not depend on the network, so
every network / seed scores the same layouts.  k lists: Ng 3-5 the equal-budget counts k = 2 n_outer = Ng n_all (n in d_sparse's
LEVELS); Ng = 2 (outer = all) the outer counts 2 n.  Two draws of one (structure, k) may coincide by chance when the candidate
set is small (small k, Ng = 2); they are kept as independent draws.

Writes results/T25_downstream/sparse_ec29/paper_varexc/random/
  per_sample_random.csv.gz   structure x k x draw x network x seed (LOCAL ONLY, gitignored; checksum in LOCAL_TABLES.tsv)
  summary_random.csv         per Ng x k x network group (seeds averaged per structure and draw first)
  meta.json

T27 (2026-12-02): `--results T27` - the T27 networks (t27_main_N2000, t27_mask_N2000, seeds 123-125; T27_NETS) and
results/T27_downstream_orient/sparse_ec29/paper_varexc/random/ (the gate reads results/T27_downstream_orient/sparse/).  With --mock:
the T27 mock networks, everything under results/T27_downstream_orient/_mock/.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import d_common as D  # noqa: E402
import d_sparse as SP  # noqa: E402

LAYOUT_BASE = 20261340          # free in DATA.md's seed registry (2026-11-30); not an excitation record
N_DRAWS = 20
TEST_SET = "paper_varexc"
NETS = [f"{g}_s{s}" for g in ("t25_main_N2000", "t25_mask_v2_N2000", "t25_maskflag_v2_N2000") for s in (123, 124, 125)]
OUT = D.T25_RESULTS / "sparse_ec29" / TEST_SET / "random"
PILOT_OUT = D.T25_MOCK_RESULTS / "ec29_random_pilot"
GATE_VARIANTS = (("outer", 4), ("all", 2))
T27_NETS = [f"{g}_s{s}" for g in ("t27_main_N2000", "t27_mask_N2000") for s in (123, 124, 125)]     # T27 (2026-12-02)


def k_list(ng: int) -> list[int]:
    """Sensor counts of one Ng: the equal-budget counts (Ng >= 3) or the outer counts (Ng = 2, outer = all)."""
    outer = {2 * n for n in SP.LEVELS}
    if ng == 2:
        return sorted(outer)
    return sorted(outer & {ng * n for n in SP.LEVELS})


def candidates(coords: np.ndarray, sampled: dict, S3) -> np.ndarray:
    """Nodes on any girder line, selected exactly as stage 3's station_nodes does (every line, x in (0, L + tol])."""
    L = float(sampled["L_mm"])
    out = []
    for y in S3.girder_ys(sampled, "all"):
        out.append(np.where((np.abs(coords[:, 1] - y) < S3.CORNER_TOL_MM)
                            & (coords[:, 0] > 0.0) & (coords[:, 0] <= L + S3.CORNER_TOL_MM))[0])
    return np.unique(np.concatenate(out)).astype(np.int64)


def draw_layout(idx: int, k: int, draw: int, cand: np.ndarray) -> np.ndarray:
    rng = np.random.default_rng(np.random.SeedSequence([LAYOUT_BASE, int(idx), int(k), int(draw)]))
    return np.sort(rng.choice(cand, size=int(k), replace=False)).astype(np.int64)


def layout_hash(nodes: np.ndarray) -> str:
    return hashlib.sha1(np.asarray(nodes, dtype=np.int64).tobytes()).hexdigest()[:12]


def init_worker(nets, ckpt, label_set, base, t_total) -> None:
    SP.init_worker(nets, ckpt, label_set, base, t_total, (), ())


def run_structure(job: tuple) -> dict:
    """job = (path, mode, n_draws).  mode "random": every k x draw; "gate": d_sparse's outer_n4 / all_n2."""
    import fr_edge_modes
    import h_common as H
    import s5_zeroshot as S5
    import simulate_uniform_inertial_u3_white_noise as SIM
    from generate_population_dataset_modes4 import _parse_params_json

    path, mode, n_draws = job
    S2, S3 = SP._ARGS["S2"], SP._ARGS["S3"]
    t0 = time.time()
    path = Path(path)
    idx = D.sample_index(path.name)
    seed = np.random.SeedSequence([int(SP._ARGS["base"]), idx])
    with np.load(path, allow_pickle=True) as d:
        sampled = _parse_params_json(d)
        stored = {k: d[k] for k in ("graph_node_ids", "edge_index", "coords_xy_mm", "x_psd", "edge_attr_cpsd_full",
                                    "edge_attr_geom", "freq_bins_hz")}
    ei = stored["edge_index"].astype(np.int64)
    coords = stored["coords_xy_mm"].astype(np.float64)
    freq_bins = stored["freq_bins_hz"].astype(np.float64)
    n = int(stored["graph_node_ids"].size)
    orient = fr_edge_modes.orientation(stored)
    ng = int(sampled["Ng"])

    sim = H.resimulate_payload(path, seed, t_total=SP._ARGS["t_total"])
    if not (np.array_equal(sim["graph_node_ids"], stored["graph_node_ids"]) and np.array_equal(sim["edge_index"], ei)):
        raise RuntimeError(f"{path.name}: re-simulated graph differs from the stored one")
    a3, fs = sim["a3"], 1.0 / SIM.DT
    resim_dx = float(np.abs(sim["features"]["x_psd"] - stored["x_psd"]).max())

    cand = candidates(coords, sampled, S3)
    layouts = []            # (meta, sensor nodes)
    if mode == "gate":
        for fam, lv in GATE_VARIANTS:
            layouts.append(({"variant": f"{fam}_n{lv}", "k": int(2 * lv if fam == "outer" else ng * lv), "draw": -1},
                            np.asarray(S3.station_nodes(coords, sampled, lv, fam), dtype=np.int64)))
    else:
        for k in k_list(ng):
            for dr in range(n_draws):
                layouts.append(({"variant": "random", "k": k, "draw": dr}, draw_layout(idx, k, dr, cand)))

    ds = D.load_dataset([path], "geom_orient", SP._ARGS["label_set"])
    g0, ft = ds[0]
    target = g0.ndata["y"].numpy().astype(np.float64)
    true_freq = ft.numpy().reshape(-1).astype(np.float64)

    rows = []
    for meta, s in layouts:
        x, ea, _, unreached = S2.propagated_inputs(a3, fs, s, ei, freq_bins)
        h = layout_hash(s)
        nodes_txt = " ".join(str(int(v)) for v in s)
        for net, (model, fstats, nstats, edge, nmode) in SP._NETS.items():
            e_in = fr_edge_modes.edge_input(edge, ea, orient)
            p, f = S5.infer(model, fstats, nstats, ei, D.node_input(x, nmode, s), e_in, n)
            r = {"sample": path.name, "Ng": ng, "n_nodes": n, "n_candidates": int(cand.size), "variant": meta["variant"],
                 "k": int(s.size), "draw": meta["draw"], "layout_hash": h, "nodes": nodes_txt,
                 "sensor_fraction": float(s.size / n), "n_unreached": int(unreached),
                 "net": net, "group": D.run_group(net), "seed": D.run_seed(net), "node_mode": nmode}
            for j, m in enumerate(D.MODES):
                r[f"mac_{m}"] = D.mac(p[:, j], target[:, j])
                r[f"ferr_{m}"] = float(abs(f[j] - true_freq[j]))
            r["mac_mean"] = float(np.mean([r[f"mac_{m}"] for m in D.MODES]))
            r["freq_mae_hz"] = float(np.mean([r[f"ferr_{m}"] for m in D.MODES]))
            rows.append(r)
    return {"sample": path.name, "rows": rows, "resim_dx": resim_dx, "n_layouts": len(layouts),
            "wall_s": round(time.time() - t0, 1)}


# ------------------------------------------------------------------------------------------------ summary
def summarise(rows: list[dict]) -> list[dict]:
    """Per Ng x k x network group.  Seeds are averaged per (structure, draw) first.
    mac_mean:  mean over structures and draws.  mac_mean_draw_sd: SD (ddof 1) over the N_DRAWS draws of the structure-mean
    (mean over the structures of one draw index) = between-draw variability of the test-set mean; p05 / p95: percentiles of the
    same N_DRAWS values.  within_structure_draw_sd: mean over structures of the SD over draws of one structure's MAC.
    mac_mean_sd_structures: SD over structures of the draw-averaged MAC.  seed_sd: SD (ddof 1) of the per-seed means."""
    import collections
    cells = collections.defaultdict(list)
    for r in rows:
        cells[(r["Ng"], r["k"], r["group"])].append(r)
    out = []
    for (ng, k, grp) in sorted(cells):
        g = cells[(ng, k, grp)]
        samples = sorted({r["sample"] for r in g})
        draws = sorted({r["draw"] for r in g})
        seeds = sorted({r["seed"] for r in g})
        si = {s: i for i, s in enumerate(samples)}
        di = {d: i for i, d in enumerate(draws)}
        o = {"Ng": ng, "k_sensors": k, "network": grp, "n_structures": len(samples), "n_draws": len(draws),
             "n_seeds": len(seeds), "sensor_fraction_mean": float(np.mean([r["sensor_fraction"] for r in g])),
             "n_nodes_mean": float(np.mean([r["n_nodes"] for r in g if r["seed"] == seeds[0] and r["draw"] == draws[0]])),
             "n_distinct_layouts_mean": float(np.mean([len({r["layout_hash"] for r in g if r["sample"] == s}) for s in samples]))}
        for c in ("mac_mean", "freq_mae_hz") + tuple(f"mac_{m}" for m in D.MODES):
            m = np.zeros((len(samples), len(draws), len(seeds)))
            cnt = np.zeros_like(m)
            for r in g:
                a = (si[r["sample"]], di[r["draw"]], seeds.index(r["seed"]))
                m[a] += float(r[c])
                cnt[a] += 1
            m = m / cnt                                   # structure x draw x seed
            sd_ = m.mean(axis=2)                          # seeds averaged per structure and draw
            M = sd_.mean(axis=0)                          # structure-mean per draw
            o[c] = float(sd_.mean())
            if c in ("mac_mean", "freq_mae_hz"):
                o[f"{c}_draw_sd"] = D.sd(list(M))
                o[f"{c}_p05_draws"], o[f"{c}_p95_draws"] = (float(v) for v in np.percentile(M, [5, 95]))
                o[f"{c}_draw_min"], o[f"{c}_draw_max"] = float(M.min()), float(M.max())
                o[f"{c}_within_structure_draw_sd"] = float(np.mean(sd_.std(axis=1, ddof=1)))
                o[f"{c}_sd_structures"] = D.sd(list(sd_.mean(axis=1)))
                o[f"{c}_seed_sd"] = D.sd(list(m.mean(axis=(0, 1))))
                o[f"{c}_lo"], o[f"{c}_hi"] = D.strat_boot(sd_.mean(axis=1), np.full(len(samples), ng))
        out.append(o)
    return out


# ------------------------------------------------------------------------------------------------ gate
def gate(rows: list[dict], ref_path: Path) -> dict:
    import csv
    ref = {}
    with gzip.open(ref_path, "rt", newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["variant"] in {f"{f}_n{n}" for f, n in GATE_VARIANTS}:
                ref[(r["net"], r["sample"], r["variant"])] = r
    cols = [f"mac_{m}" for m in D.MODES] + ["mac_mean", "freq_mae_hz"] + [f"ferr_{m}" for m in D.MODES]
    worst, worst_mac, n_cmp, missing = 0.0, 0.0, 0, 0
    per_col = {c: 0.0 for c in cols}
    for r in rows:
        q = ref.get((r["net"], r["sample"], r["variant"]))
        if q is None:
            missing += 1
            continue
        n_cmp += 1
        for c in cols:
            dlt = abs(float(r[c]) - float(q[c]))
            per_col[c] = max(per_col[c], dlt)
            worst = max(worst, dlt)
            if c.startswith("mac_"):
                worst_mac = max(worst_mac, dlt)
        if int(q["n_sensors"]) != r["k"]:
            raise RuntimeError(f"sensor count differs for {r['sample']} {r['variant']}: {q['n_sensors']} vs {r['k']}")
    return {"n_compared": n_cmp, "n_missing_in_reference": missing, "max_abs_diff_all": worst,
            "max_abs_diff_mac": worst_mac, "per_column_max_abs_diff": per_col}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--nets", nargs="+", default=NETS)
    ap.add_argument("--ckpt", default="best_model")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--per-ng", type=int, default=None, help="first K structures per Ng (gate / pilot)")
    ap.add_argument("--n-draws", type=int, default=N_DRAWS)
    ap.add_argument("--batch", type=int, default=40, help="structures per process pool (fresh pool per batch)")
    ap.add_argument("--gate", action="store_true", help="reproduce d_sparse's outer_n4 / all_n2 with this code")
    ap.add_argument("--pilot", action="store_true", help="random layouts for --per-ng structures, written to _mock/")
    ap.add_argument("--results", choices=["T25", "T27"], default="T25",
                    help="T27: the T27 networks and results/T27_downstream_orient/sparse_ec29/... (T27_NETS)")
    ap.add_argument("--mock", action="store_true", help="with --results T27: the T27 mock networks, results under _mock/")
    a = ap.parse_args()
    global OUT, PILOT_OUT
    sparse_root = D.T25_RESULTS / "sparse"
    if a.results == "T27":                                   # T27 (2026-12-02)
        D.set_mock(a.mock)
        root = D.t27_results_root()
        OUT, PILOT_OUT, sparse_root = root / "sparse_ec29" / TEST_SET / "random", root / "ec29_random_pilot", root / "sparse"
        if a.nets == NETS:
            if a.mock:
                import d_score as S
                a.nets = S.t27_mock_nets(("t27main", "t27mask"))
            else:
                a.nets = list(T27_NETS)
    elif a.mock:
        raise SystemExit("--mock is for --results T27 (the T25 pilot is --pilot)")
    if a.workers > 4:
        raise SystemExit("at most 4 workers (hard limit of this stage)")
    ts = D.test_sets()[TEST_SET]
    label_set = "v2"
    files = D.test_files(TEST_SET, label_set=label_set)
    if a.per_ng:
        files = [f for g in D.C.NG_VALUES for f in [x for x in files if f"_Ng{g}_" in x.name][: a.per_ng]]
    small = a.gate or a.pilot
    out = PILOT_OUT if small else OUT
    out.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("OMP_NUM_THREADS", str(D.THREADS))
    mode = "gate" if a.gate else "random"
    t0 = time.time()

    parts = out / "_parts"
    parts.mkdir(exist_ok=True)
    todo = [f for f in files if small or not (parts / f"{f.stem}.json.gz").exists()]
    D.log(f"{len(files)} structures, {len(files) - len(todo)} already done, mode {mode}, nets {len(a.nets)}, workers {a.workers}")
    rows_new, diags = [], []
    for b in range(0, len(todo), a.batch):
        chunk = todo[b: b + a.batch]
        with ProcessPoolExecutor(max_workers=max(1, min(a.workers, len(chunk))), initializer=init_worker,
                                 initargs=(a.nets, a.ckpt, label_set, ts.base, ts.t_total)) as ex:
            for res in ex.map(run_structure, [(str(f), mode, a.n_draws) for f in chunk]):
                diags.append({k: v for k, v in res.items() if k != "rows"})
                if small:
                    rows_new += res["rows"]
                else:
                    with gzip.open(parts / f"{Path(res['sample']).stem}.json.gz", "wt", encoding="utf-8") as fh:
                        json.dump(res["rows"], fh)
        el = time.time() - t0
        done = min(b + a.batch, len(todo))
        D.log(f"[{done:>4}/{len(todo)}] {el / 60:.1f} min, ~{el / done * (len(todo) - done) / 60:.1f} min left")

    if a.gate:
        res = gate(rows_new, sparse_root / TEST_SET / "per_sample.csv.gz")
        res.update({"structures": [f.name for f in files], "variants": [f"{f}_n{n}" for f, n in GATE_VARIANTS],
                    "nets": a.nets})
        D.write_json(out / "gate.json", res)
        D.log(f"GATE vs d_sparse per_sample: {res['n_compared']} rows compared, max |dMAC| {res['max_abs_diff_mac']:.3e}, "
              f"max |d any metric| {res['max_abs_diff_all']:.3e}")
        return 0
    if a.pilot:
        wall = [d["wall_s"] for d in diags]
        D.write_json(out / "pilot.json", {"diags": diags, "mean_wall_s_per_structure": float(np.mean(wall)),
                                          "total_wall_s": time.time() - t0})
        D.write_csv(out / "per_sample_pilot.csv.gz", rows_new)
        D.log(f"pilot: mean {np.mean(wall):.1f} s per structure (per worker)")
        return 0

    # merge every part (resume-safe), then the final tables
    rows = []
    allfiles = sorted(parts.glob("*.json.gz"))
    for p in allfiles:
        with gzip.open(p, "rt", encoding="utf-8") as fh:
            rows += json.load(fh)
    if len(allfiles) != len(files):
        raise SystemExit(f"{len(allfiles)} parts for {len(files)} structures")
    D.write_csv(out / "per_sample_random.csv.gz", rows)
    summ = summarise(rows)
    D.write_csv(out / "summary_random.csv", summ)
    sha = hashlib.sha256((out / "per_sample_random.csv.gz").read_bytes()).hexdigest()
    rel = (out / "per_sample_random.csv.gz").relative_to(D.REPO).as_posix()
    (out / "LOCAL_TABLES.tsv").write_text(
        f"path\tbytes\tsha256\n{rel}\t{(out / 'per_sample_random.csv.gz').stat().st_size}\t{sha}\n", encoding="utf-8")
    ngs = sorted({r["Ng"] for r in rows})
    D.write_json(out / "meta.json", {
        "stage": "pipeline/d_ec29_random.py (EC-29 random layouts at identical sensor counts)",
        "test_set": TEST_SET, "exc_base": ts.base, "t_total": ts.t_total, "label_set": label_set, "ckpt": a.ckpt,
        "nets": a.nets, "networks": sorted({D.run_group(n) for n in a.nets}),
        "LAYOUT_BASE": LAYOUT_BASE, "n_draws": a.n_draws,
        "layout_rng": "np.random.default_rng(SeedSequence([LAYOUT_BASE, structure_index, k, draw])).choice(candidates, k, replace=False), "
                      "sorted; independent of the network, so every network / seed scores the same layouts",
        "candidate_nodes": "nodes on any girder line (|y - j dy| < CORNER_TOL_MM, 0 < x <= L + tol), as stage 3's station_nodes selects",
        "k_lists": {str(g): k_list(g) for g in ngs},
        "n_structures": {str(g): len({r["sample"] for r in rows if r["Ng"] == g}) for g in ngs},
        "n_rows": len(rows),
        "n_layouts": len({(r["sample"], r["k"], r["draw"]) for r in rows}),
        "resim_x_psd_maxdiff": max(d["resim_dx"] for d in diags) if diags else None,
        "scoring": "d_sparse pipeline by import (same record, S2.propagated_inputs, fr_edge_modes.edge_input, D.node_input with the "
                   "measured flag at the sensor nodes, S5.infer, D.mac)",
        "summary": "seeds averaged per (structure, draw); *_draw_sd / p05 / p95 = SD / 5-95 % percentiles over the draws of the "
                   "structure-mean; *_within_structure_draw_sd = mean over structures of the SD over draws; *_lo/_hi = stratified "
                   "structure bootstrap of the draw-averaged MAC (D.strat_boot); *_seed_sd = SD over the seeds of the per-seed means",
        "per_sample_sha256": sha, "wall_s_last_invocation": round(time.time() - t0, 1)})
    D.log(f"wrote {out} ({len(rows)} rows, {(time.time() - t0) / 60:.1f} min this invocation)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
