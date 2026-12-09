"""T25 - how many measured nodes does a network need?  (E14 / s8, redone under the own-record protocol.)

    python tools/run_stage.py pipeline/d_sparse.py --nets t25_main_N2000_s123 ... --test-set paper_varexc [--workers 4]
    python tools/run_stage.py pipeline/d_sparse.py --mock              # 2 structures, 2 layouts, 2 stand-in networks

Per test structure (the generator's own FE solve and broadband simulation, RE-SIMULATED WITH THE TEST SET'S OWN RECORD:
h_common.resimulate_payload(sample, SeedSequence([base, structure index])), base 20261126 for paper_varexc; the archive's
s8 re-simulated every structure with the shared seed 12345, which is not the record the own-record test inputs hold):
  full    the stored test input (node PSD, coherency)
  zeros   nothing measured: node features zero and coherency zero; the orientation, which is geometry and not a
          measurement, is KEPT (a network without a coherency input sees no difference to `full` except its node features)
  n<k>    k stations per chosen girder line at x = L(1 - j/k), j = 0..k-1 (front beam always, hinge line never; E14 stage 3's
          station_nodes), families outer (the two outermost girders, 2k sensors) and all (every girder, Ng x k); every other node
          filled by the production propagation operator (50 iterations, E5 order 'A': PSD at the sensors -> propagate ->
          row-normalise; time series -> propagate -> complex coherency on every edge)
  levels  k = 1, 2, 3, 4, 5, 6, 8, 10, 12
The propagated inputs do not depend on the network, so they are built once per structure and every network in --nets is
applied to them.  Edge inputs by the network's edge mode (fr_edge_modes.edge_input): the 800-d coherency is the propagated one
(zeros for `zeros`), the 2-d orientation is the stored geometry (not propagated, never zeroed).

Checks per structure (diagnostics.csv): the re-simulated node PSD and edge coherency against the stored test input (the
test set was built by the same path with the same seed, so they agree to ~1e-6; larger means the base is wrong),
node / edge identity, and that no node is unreached by the propagation.

Node input: a network trained with the measured flag (node mode psd_mask, the maskflag arm; read from its run folder)
gets flag 1 at the nodes that are measured in the variant and 0 elsewhere: `full` all ones, `zeros` all zeros, a layout
1 at its sensor nodes.  Under v2 labels a structure without v2 labels is left out and counted (none in the T25 sets).

T27 (2026-12-02): `--results T27` writes to results/T27_downstream_orient/sparse/<test set><tag>; --group t27main | t27mask | ...
(T27 names).  --mock --results T27: the T27 mock main and mask networks, one structure per Ng, every level (so d_ec29 finds its
equal-budget pairs) unless --levels is given.

Writes results/T25_downstream/sparse/<test set>/{per_sample.csv.gz, summary.csv, group_summary.csv, diagnostics.csv, meta.json,
preds/<net>.npz} - preds hold every (structure, variant) per-node prediction (float32), so later metrics need no inference.
"""

from __future__ import annotations

import argparse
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

LEVELS = (1, 2, 3, 4, 5, 6, 8, 10, 12)
FAMILIES = ("outer", "all")
_NETS: dict = {}
_ARGS: dict = {}


def _e14():
    import sensor_propagation as S
    return S, S


def init_worker(nets: list[str], ckpt: str, label_set: str, base: int, t_total: float, levels, families) -> None:
    import torch
    S2, S3 = _e14()
    torch.set_num_threads(D.THREADS)
    _ARGS.update(dict(label_set=label_set, base=base, t_total=t_total, levels=tuple(levels), families=tuple(families),
                      S2=S2, S3=S3))
    for n in nets:
        rd = D.resolve_run(n)
        model, fstats, nstats, checkpoint = D.load_net(rd, ckpt)
        _NETS[n] = (model, fstats, nstats, checkpoint["config"]["edge_feature_mode"], D.node_mode(rd, ckpt))


def run_structure(path: str) -> dict:
    """Everything for one test structure: inputs once, every network on every variant."""
    import fr_edge_modes
    import h_common as H
    import s5_zeroshot as S5
    import simulate_uniform_inertial_u3_white_noise as SIM
    from generate_population_dataset_modes4 import _parse_params_json

    S2, S3 = _ARGS["S2"], _ARGS["S3"]
    t0 = time.time()
    path = Path(path)
    idx = D.sample_index(path.name)
    seed = np.random.SeedSequence([int(_ARGS["base"]), idx])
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

    sim = H.resimulate_payload(path, seed, t_total=_ARGS["t_total"])
    if not (np.array_equal(sim["graph_node_ids"], stored["graph_node_ids"]) and np.array_equal(sim["edge_index"], ei)):
        raise RuntimeError(f"{path.name}: re-simulated graph differs from the stored one")
    a3, fs = sim["a3"], 1.0 / SIM.DT
    x_resim = S3.node_psd_features(a3, fs)
    e_resim = S3.edge_features(ei, a3, fs, freq_bins)
    diag = {"sample": path.name, "Ng": ng, "n_nodes": n, "n_edges": int(ei.shape[1]),
            "x_psd_resim_maxdiff": float(np.abs(sim["features"]["x_psd"] - stored["x_psd"]).max()),
            "x_psd_fs_check": float(np.abs(x_resim - sim["features"]["x_psd"]).max()),
            "coherency_resim_maxdiff": float(np.abs(sim["features"]["edge_attr_cpsd_full"] - stored["edge_attr_cpsd_full"]).max()),
            "coherency_fs_check": float(np.abs(e_resim - sim["features"]["edge_attr_cpsd_full"]).max())}

    zero_x = np.zeros_like(stored["x_psd"])
    zero_e = np.zeros_like(stored["edge_attr_cpsd_full"])
    # variant -> (family, level, x, coherency, n sensors, measured node indices for the psd_mask flag; None = every node)
    variants = {"zeros": ("none", "zeros", zero_x, zero_e, 0, np.zeros(0, dtype=np.int64)),
                "full": ("none", "full", stored["x_psd"], stored["edge_attr_cpsd_full"], n, None)}
    unreached = 0
    for fam in _ARGS["families"]:
        for lv in _ARGS["levels"]:
            s = S3.station_nodes(coords, sampled, lv, fam)
            x, ea, _, un = S2.propagated_inputs(a3, fs, s, ei, freq_bins)
            unreached += un
            variants[f"{fam}_n{lv}"] = (fam, f"n{lv}", x, ea, int(s.size), np.asarray(s, dtype=np.int64))
    diag["n_unreached_total"] = int(unreached)

    # labels through the label-set loader (the stored signed shapes for "orig")
    ds = D.load_dataset([path], "geom_orient", _ARGS["label_set"])
    g0, ft = ds[0]
    target = g0.ndata["y"].numpy().astype(np.float64)
    true_freq = ft.numpy().reshape(-1).astype(np.float64)

    rows, preds = [], {}
    for net, (model, fstats, nstats, edge, nmode) in _NETS.items():
        for vname, (fam, lvl, x, ea, ns, measured) in variants.items():
            e_in = fr_edge_modes.edge_input(edge, ea, orient)
            p, f = S5.infer(model, fstats, nstats, ei, D.node_input(x, nmode, measured), e_in, n)
            preds[f"{net}|{vname}"] = p.astype(np.float32)
            preds[f"{net}|{vname}|freq"] = f.astype(np.float32)
            r = {"net": net, "group": D.run_group(net), "seed": D.run_seed(net), "edge": edge, "node_mode": nmode,
                 "sample": path.name, "Ng": ng,
                 "variant": vname, "family": fam, "level": lvl, "n_sensors": ns, "n_nodes": n}
            for j, m in enumerate(D.MODES):
                r[f"mac_{m}"] = D.mac(p[:, j], target[:, j])
                r[f"freq_pred_{m}_hz"] = float(f[j])
                r[f"ferr_{m}"] = float(abs(f[j] - true_freq[j]))
            r["mac_mean"] = float(np.mean([r[f"mac_{m}"] for m in D.MODES]))
            r["freq_mae_hz"] = float(np.mean([r[f"ferr_{m}"] for m in D.MODES]))
            rows.append(r)
    diag["wall_s"] = round(time.time() - t0, 1)
    return {"rows": rows, "diag": diag, "preds": preds}


def summarise(rows: list[dict]) -> list[dict]:
    out = []
    for net, vname in sorted({(r["net"], r["variant"]) for r in rows}):
        g = [r for r in rows if r["net"] == net and r["variant"] == vname]
        ng = np.array([r["Ng"] for r in g])
        s = {"net": net, "group": g[0]["group"], "seed": g[0]["seed"], "variant": vname, "family": g[0]["family"],
             "level": g[0]["level"], "n": len(g), "n_sensors_mean": float(np.mean(D.num(g, "n_sensors"))),
             "share_nodes_measured": float(np.mean(D.num(g, "n_sensors") / D.num(g, "n_nodes")))}
        for c in [f"mac_{m}" for m in D.MODES] + ["mac_mean", "freq_mae_hz"] + [f"ferr_{m}" for m in D.MODES]:
            v = D.num(g, c)
            s[c] = float(v.mean())
            if c in ("mac_mean", "freq_mae_hz"):
                s[f"{c}_lo"], s[f"{c}_hi"] = D.strat_boot(v, ng)
        out.append(s)
    return out


def group_summary(rows: list[dict]) -> list[dict]:
    """Seed-averaged per structure, then the stratified structure bootstrap; seed SD alongside."""
    out = []
    for grp, vname in sorted({(r["group"], r["variant"]) for r in rows}):
        g = [r for r in rows if r["group"] == grp and r["variant"] == vname]
        seeds = sorted({r["seed"] for r in g}, key=lambda x: (x is None, x))
        samples = sorted({r["sample"] for r in g})
        ng = np.array([D.sample_ng(s) for s in samples])
        r0 = {"group": grp, "variant": vname, "family": g[0]["family"], "level": g[0]["level"], "n_seeds": len(seeds),
              "n_sensors_mean": float(np.mean(D.num(g, "n_sensors")))}
        for c in ("mac_mean", "freq_mae_hz") + tuple(f"mac_{m}" for m in D.MODES):
            tab = {(r["sample"], r["seed"]): float(r[c]) for r in g}
            v = np.array([np.mean([tab[(s, sd_)] for sd_ in seeds if (s, sd_) in tab]) for s in samples])
            r0[c] = float(v.mean())
            if c in ("mac_mean", "freq_mae_hz"):
                r0[f"{c}_lo"], r0[f"{c}_hi"] = D.strat_boot(v, ng)
                per_seed = [float(np.mean([float(r[c]) for r in g if r["seed"] == sd_])) for sd_ in seeds]
                r0[f"{c}_seed_sd"] = D.sd(per_seed)
        out.append(r0)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--nets", nargs="+", default=None)
    ap.add_argument("--group", choices=["main", "sweep", "ec04", "mask", "maskflag", "mock", "t27main", "t27sweep", "t27mask", "t27mock", "t28mask", "t28mock"],
                    default=None)
    ap.add_argument("--test-set", default="paper_varexc")
    ap.add_argument("--exc-base", type=int, default=None, help="excitation base of the test set (default: the registry's)")
    ap.add_argument("--ckpt", default="best_model")
    ap.add_argument("--levels", type=int, nargs="+", default=list(LEVELS))
    ap.add_argument("--families", nargs="+", default=list(FAMILIES), choices=list(FAMILIES))
    ap.add_argument("--label-set", default="v2", choices=["orig", "v2"],
                    help="labels of the test structures (default v2; orig for archived stand-in networks)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--per-ng", type=int, default=None, help="first K structures per Ng (smoke / pilot)")
    ap.add_argument("--tag", default="")
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--results", choices=["T25", "T27", "T28"], default="T25",
                    help="T27: write to results/T27_downstream_orient/sparse/<set><tag> (T27 networks)")
    a = ap.parse_args()
    D.set_mock(a.mock)
    if a.results == "T28":
        D.use_t28_results()
        if a.tag == "_gate":
            D.out_dir = lambda analysis: D.t28_out_dir("_gate/" + analysis.removesuffix("_gate"))
        if a.levels == list(LEVELS):
            a.levels = list(range(1, 9))
        if a.families == list(FAMILIES):
            a.families = ["outer"]
        if a.mock:
            a.nets = a.nets or D.t28_group_names("t28mock")
            a.per_ng, a.workers = 1, min(a.workers, 2)
    if a.results == "T27":                                   # T27 (2026-12-02)
        D.use_t27_results()
        if a.mock:
            if a.test_set.startswith("T24"):
                raise SystemExit("--mock never reads the T24 sets here")
            import d_score as S
            a.nets = a.nets or S.t27_mock_nets(("t27main", "t27mask"))
            a.per_ng, a.workers = 1, min(a.workers, 2)
    if a.mock and a.results not in ("T27", "T28"):
        if a.test_set.startswith("T24"):
            raise SystemExit("--mock never reads the sealed T24 sets")
        a.nets = a.nets or ["ec_t22_K1_cohorient_signinv_N600_s123", "ec_t22_K1_orient_signinv_N600_s123"]
        a.levels, a.families, a.per_ng, a.workers = [2, 4], ["outer", "all"], 1, min(a.workers, 2)
    if a.nets is None:
        import d_score as S
        a.nets = S.resolve_nets(a)
    ts = D.test_sets().get(a.test_set)
    base = a.exc_base if a.exc_base is not None else (ts.base if ts else None)
    if base is None:
        raise SystemExit(f"test set {a.test_set!r} has no excitation base: pass --exc-base")
    t_total = ts.t_total if ts else 60.0
    files = D.test_files(a.test_set, label_set=a.label_set)
    if a.per_ng:
        files = [f for g in D.C.NG_VALUES for f in [x for x in files if f"_Ng{g}_" in x.name][: a.per_ng]]
    out = D.out_dir(f"sparse/{a.test_set}{a.tag}")
    os.environ.setdefault("OMP_NUM_THREADS", str(D.THREADS))
    t0 = time.time()
    rows, diags, preds = [], [], {}
    with ProcessPoolExecutor(max_workers=max(1, min(a.workers, len(files))), initializer=init_worker,
                             initargs=(a.nets, a.ckpt, a.label_set, base, t_total, a.levels, a.families)) as ex:
        for i, res in enumerate(ex.map(run_structure, [str(f) for f in files]), 1):
            rows += res["rows"]
            diags.append(res["diag"])
            for k, v in res["preds"].items():
                preds[(res["diag"]["sample"], k)] = v
            if i % 25 == 0 or i == len(files):
                el = time.time() - t0
                D.log(f"[{i:>4}/{len(files)}] {el / 60:.1f} min, ~{el / i * (len(files) - i) / 60:.1f} min left "
                      f"(resim dx {res['diag']['x_psd_resim_maxdiff']:.1e})")
                D.write_csv(out / "per_sample_partial.csv.gz", rows)          # partial results as we go
    D.write_csv(out / "per_sample.csv.gz", rows)
    (out / "per_sample_partial.csv.gz").unlink(missing_ok=True)
    D.write_csv(out / "diagnostics.csv", diags)
    summ = summarise(rows)
    D.write_csv(out / "summary.csv", summ)
    D.write_csv(out / "group_summary.csv", group_summary(rows))
    (out / "preds").mkdir(exist_ok=True)
    for net in a.nets:
        mine = {f"{s}|{k.split('|', 1)[1]}": v for (s, k), v in preds.items() if k.startswith(net + "|")}
        np.savez_compressed(out / "preds" / f"{net}.npz", **mine)
    worst = max(d["x_psd_resim_maxdiff"] for d in diags)
    D.write_json(out / "meta.json", {
        "test_set": a.test_set, "exc_base": base, "t_total": t_total, "nets": a.nets, "ckpt": a.ckpt, "levels": a.levels,
        "families": a.families, "label_set": a.label_set, "n_structures": len(files), "resim_x_psd_maxdiff": worst,
        "n_dropped_no_label": sum(len(v) for v in D.DROPPED_NO_LABEL.values()),
        "node_modes": {n: D.node_mode(D.resolve_run(n), a.ckpt) for n in a.nets},
        "psd_mask_flag": "full: all 1; zeros: all 0; layout: 1 at its sensor nodes",
        "resim_coherency_maxdiff": max(d["coherency_resim_maxdiff"] for d in diags),
        "zeros_reference": "node features and coherency zeroed, orientation kept",
        "bootstrap": f"structures within Ng, {D.BOOT_N} replicates, seed {D.BOOT_SEED}",
        "mock": a.mock, "wall_s": round(time.time() - t0, 1)})
    for s in summ:
        if s["variant"] in ("full", "zeros") or s["variant"].endswith(f"n{a.levels[-1]}"):
            D.log(f"{s['net']:<42} {s['variant']:<10} sensors {s['n_sensors_mean']:6.1f}  MAC {s['mac_mean']:.3f}  "
                  f"f-MAE {s['freq_mae_hz']:.3f} Hz")
    D.log(f"re-simulation vs stored test input: max |dx_psd| {worst:.2e}; wrote {out} ({time.time() - t0:.0f} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
