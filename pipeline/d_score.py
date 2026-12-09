"""T25 - synthetic scoring of trained networks on a test set (in-domain performance, sweep, ablation, robustness).

    python tools/run_stage.py pipeline/d_score.py --nets t25_main_N2000_s123 t25_main_N2000_s124 ... \
        --test-set paper_varexc [--ckpts best_model best_shape_model last_model] [--workers 4]
    python tools/run_stage.py pipeline/d_score.py --group sweep --test-set paper_varexc      # every t25_sweep_* run
    python tools/run_stage.py pipeline/d_score.py --group sweep --split val                   # each run on its OWN validation set
    python tools/run_stage.py pipeline/d_score.py --mock                                      # tiny stand-in run

The TEST SET IS A PARAMETER (d_common.test_sets(): paper_varexc, paper_varexc_T120, the ten T22 sets, and the sealed
T24_unseen_in / T24_unseen_out).  Nothing reads a sealed set unless it is named here.  --mock never touches T24.

Per (network, checkpoint): MAC per mode against the FE target over every graph node (signed prediction, sign-blind
MAC, as p_eval.score), signed cosine, frequency prediction / truth / absolute error per mode, MAE, the prediction's
RMS, forward time per structure (CPU, 2 torch threads).  Checkpoints: best_model (best validation total loss),
best_shape_model (best validation shape loss, WP-A) and last_model; a missing one is skipped with a note.

Uncertainty, stated (EC-24):
  * summary.csv     bootstrap 95 % interval of a run's mean over the TEST STRUCTURES: unit = structure, resampled with
                    replacement within each girder count Ng (125 per Ng; every replicate keeps the Ng composition),
                    2000 replicates, percentile interval, seed 20261226.  Training randomness is NOT in it.
  * seed_table.csv  training-seed spread, separately: mean, SD (ddof 1), min, max over the seeds 123-125 of each run's
                    test-set mean (3 values per group).
  * group_summary.csv  the structure-level bootstrap of the seed-AVERAGED metric (each structure's metric averaged over
                    the group's seeds first, then bootstrapped as above): the interval to quote for a group.
Writes results/T25_downstream/score/<test set>/{per_sample.csv.gz, summary.csv, seed_table.csv, group_summary.csv,
meta.json, preds/<run>__<ckpt>.npz} - the npz hold the per-node predictions and targets (concatenated over structures,
`node_counts` splits them), so any later metric needs no re-inference.

--split val (the sweep's validation learning curve, EC-27): every network is scored on ITS OWN validation structures
(the run folder's val_split.txt, read from the folder it trained from, config.json dataset_root; for a mask arm that is
the pool-0 masked input it validated on), labels --label-set (v2), the three checkpoints.  The validation sets differ
between seeds (per-seed split draws), so there is no seed-averaged group_summary; instead val_curve.csv: per run and
checkpoint, N, seed, split draw, mean MAC, frequency MAE (with the structure bootstrap) and, from the run, the best
validation total / shape loss and their epochs (run_summary.json, training_history.csv).  Output: score/val<tag>/.

Architecture x edge-input networks (t25_arch_*, kind "arch"; `--group arch`): the checkpoint's config says whether the network is
EdgeGATConv or GraphSAGE (d_common.ckpt_arch); a GraphSAGE network is scored through GraphSAGE_Modal_GNN's dataset and model, with the
same graphs, labels (v2), MAC / frequency columns and per-node prediction files.  The EdgeGAT sixth cell, t25_sweep_N2000_s*, is scored
with them: `--nets t25_sweep_N2000_s123 ... t25_arch_*` (or --group arch plus the three sweep networks, --tag to keep them apart).

T27 (2026-12-02, the orientation redo; `--results T27` writes to results/T27_downstream_orient/score/<set><tag>): --group t27main |
t27sweep | t27mask (d_common.t27_group_names; a reused sweep run is scored under its T27 name, d_common.resolve_run maps it to the run
folder).  With --mock --results T27 the T27 mock networks are the default list, and the T24 sets may be read (a code check; T24 is an
ordinary test set since 2026-12-01).

Node input: each network's node mode is read from its run folder (d_common.node_mode); a psd_mask network sees the
measured flag of each sample (all ones on the stored dense test inputs, the sample's mask_sensor_nodes on masked ones).
Under v2 labels a structure without v2 labels is left out and counted (meta.json dropped_no_label; none in the T25 sets).
"""

from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import d_common as D  # noqa: E402

MODES = D.MODES
KEY = ("run", "ckpt")
T27_GROUPS = ("t27main", "t27sweep", "t27mask", "t27mock")       # T27 (2026-12-02): --group values of every T27-aware stage


def t27_mock_nets(kinds=("t27main", "t27sweep", "t27mask")) -> list[str]:
    """The T27 mock networks of these kinds that are trained (runs/T27_mock, or the reused T25 mock), in registry order."""
    out = []
    for n, s in D._t27_mock_specs("v2").items():
        try:
            ok = s.extra.get("t27_kind") in kinds and (D.resolve_run(n) / "checkpoints" / "best_model.pt").exists()
        except FileNotFoundError:
            ok = False
        if ok:
            out.append(n)
    return out


def score_task(task: tuple) -> dict:
    """One network on one test set, every available checkpoint.  Returns rows, per-ckpt info, notes."""
    run, test_set, ckpts, label_set, limit, out_preds, mock = task
    import torch
    import GraphSAGE_Modal_GNN as gs

    D.set_mock(mock)
    torch.set_num_threads(D.THREADS)
    rd = D.resolve_run(run)
    if test_set == "val":
        files = D.label_filter(val_files(rd), label_set, f"val:{run}")
        files = D.spread_files(files, limit) if (mock and limit) else (files[:limit] if limit else files)
    elif mock:
        files = D.spread_files(D.test_files(test_set, label_set=label_set), limit or 8)
    else:
        files = D.test_files(test_set, limit, label_set=label_set)
    rows, notes, info = [], [], {}
    ds_cache = {}
    for ck in ckpts:
        if not (rd / "checkpoints" / f"{ck}.pt").exists():
            notes.append(f"{run}: no {ck}.pt - skipped")
            continue
        model, fstats, nstats, checkpoint = D.load_net(rd, ck)
        edge = checkpoint["config"]["edge_feature_mode"]
        mode = D.node_mode(rd, ck)
        arch = D.ckpt_arch(checkpoint["config"])          # "graphsage" for the T25 arch jobs' GraphSAGE networks
        if (edge, mode, arch) not in ds_cache:
            ds_cache[(edge, mode, arch)] = D.load_dataset(files, edge, label_set, mode, arch)
        ds = ds_cache[(edge, mode, arch)]
        pred_l, tgt_l, nodes, fp_l, ft_l, fwd = [], [], [], [], [], []
        with torch.no_grad():
            for i, f in enumerate(files):
                g, ft = ds[i]
                if nstats is not None:                       # runs trained with input normalisation (none of T25's)
                    from infer_phase2a_unseen_structure_edgegat import apply_input_normalization
                    g = g.clone() if hasattr(g, "clone") else g
                    apply_input_normalization(g, nstats)
                t0 = time.perf_counter()
                o = model(g, g.ndata["x"], g.edata["edge_x"])
                fwd.append((time.perf_counter() - t0) * 1000.0)
                p = o.pred_mode_shape_abs.numpy().astype(np.float64)
                y = g.ndata["y"].numpy().astype(np.float64)
                fp = gs.denormalize_frequency_predictions(o.pred_freq, fstats).numpy().reshape(-1)
                ftrue = ft.numpy().reshape(-1)
                r = {"run": run, "group": D.run_group(run), "seed": D.run_seed(run), "ckpt": ck,
                     "ckpt_epoch": int(checkpoint.get("epoch", -1)), "edge": edge, "node_mode": mode, "test_set": test_set,
                     "sample": f.name, "Ng": D.sample_ng(f.name), "fwd_ms": fwd[-1]}
                for j, m in enumerate(MODES):
                    c = float(p[:, j] @ y[:, j] / (np.linalg.norm(p[:, j]) * np.linalg.norm(y[:, j]) + 1e-12))
                    r[f"mac_{m}"], r[f"cos_{m}"] = c * c, c
                    r[f"rms_{m}"] = float(np.sqrt(np.mean(p[:, j] ** 2)))
                    r[f"freq_pred_{m}_hz"], r[f"freq_true_{m}_hz"] = float(fp[j]), float(ftrue[j])
                    r[f"freq_abs_err_{m}_hz"] = float(abs(fp[j] - ftrue[j]))
                r["mac_mean"] = float(np.mean([r[f"mac_{m}"] for m in MODES]))
                r["freq_mae_hz"] = float(np.mean([r[f"freq_abs_err_{m}_hz"] for m in MODES]))
                rows.append(r)
                pred_l.append(p.astype(np.float32)); tgt_l.append(y.astype(np.float32)); nodes.append(p.shape[0])
                fp_l.append(fp.astype(np.float32)); ft_l.append(ftrue.astype(np.float32))
        if out_preds is not None:
            Path(out_preds).mkdir(parents=True, exist_ok=True)
            np.savez_compressed(Path(out_preds) / f"{run}__{ck}.npz", pred=np.concatenate(pred_l), target=np.concatenate(tgt_l),
                                node_counts=np.asarray(nodes), names=np.asarray([f.name for f in files]),
                                freq_pred=np.stack(fp_l), freq_true=np.stack(ft_l), mode_names=np.asarray(MODES))
        info[ck] = {"epoch": int(checkpoint.get("epoch", -1)), "edge": edge, "node_mode": mode}
    return {"rows": rows, "notes": notes, "info": info, "dropped": dict(D.DROPPED_NO_LABEL)}


def val_files(rd: Path) -> list[Path]:
    """A run's own validation structures: val_split.txt in the folder it trained from (config.json dataset_root, or phase1_dir for GraphSAGE)."""
    import json
    cfg = json.loads((Path(rd) / "config.json").read_text(encoding="utf-8"))
    root = Path(cfg.get("dataset_root") or cfg["phase1_dir"])   # GraphSAGE configs name it phase1_dir
    if not root.exists():       # a run trained on another computer: its config names that machine's path; use this repo's data/<same tail>
        for i, part in enumerate(root.parts):
            if part.lower() == "data" and (D.DATA.joinpath(*root.parts[i + 1:])).exists():
                root = D.DATA.joinpath(*root.parts[i + 1:])
                break
    return [root / n for n in D.read_csv_lines(Path(rd) / "val_split.txt")]


def val_curve(summ: list[dict]) -> list[dict]:
    """Per run x checkpoint: the validation-set scores and the run's own best validation losses."""
    import json
    out = []
    for s in summ:
        rd = D.resolve_run(s["run"])
        r = {k: s[k] for k in ("run", "group", "seed", "ckpt", "ckpt_epoch", "n", "mac_mean", "mac_mean_lo", "mac_mean_hi",
                               "freq_mae_hz", "freq_mae_hz_lo", "freq_mae_hz_hi") if k in s}
        r.update({f"mac_{m}": s[f"mac_{m}"] for m in MODES})
        try:
            r["N"] = int(s["group"].split("_N")[1].split("_")[0])
        except (IndexError, ValueError):
            r["N"] = None
        r["split_draw"] = D.SPLIT_DRAW.get(s["seed"]) if s["seed"] is not None else None
        sj = rd / "run_summary.json"
        if sj.exists():
            j = json.loads(sj.read_text(encoding="utf-8"))
            r.update({"best_epoch": j.get("best_epoch"), "best_val_loss": j.get("best_val_loss"),
                      "best_shape_epoch": j.get("best_shape_epoch"), "best_val_loss_shape": j.get("best_val_loss_shape"),
                      "epochs": j.get("epochs")})
            if j.get("split_draw") is not None:          # T26 seed-vs-split runs: the draw is not the seed's own
                r["split_draw"] = j["split_draw"]
        h = D.read_csv(rd / "training_history.csv")
        if h:
            vt, vs = D.num(h, "val_loss_total"), D.num(h, "val_loss_shape")
            r.update({"hist_min_val_loss_total": float(vt.min()), "hist_min_val_loss_shape": float(vs.min()),
                      "hist_last_val_loss_total": float(vt[-1]),
                      "hist_min_val_freq_mae_hz": float(D.num(h, "val_freq_mae_hz").min())})
        out.append(r)
    return out


def summarise(rows: list[dict]) -> list[dict]:
    out = []
    keys = sorted({(r["run"], r["ckpt"]) for r in rows})
    for run, ck in keys:
        g = [r for r in rows if r["run"] == run and r["ckpt"] == ck]
        ng = np.array([r["Ng"] for r in g])
        s = {"run": run, "group": g[0]["group"], "seed": g[0]["seed"], "ckpt": ck, "ckpt_epoch": g[0]["ckpt_epoch"],
             "edge": g[0]["edge"], "test_set": g[0]["test_set"], "n": len(g)}
        for col in [f"mac_{m}" for m in MODES] + ["mac_mean", "freq_mae_hz"] + [f"freq_abs_err_{m}_hz" for m in MODES]:
            v = D.num(g, col)
            s[col] = float(v.mean())
            if col in ("mac_mean", "freq_mae_hz") or col.startswith("mac_"):
                s[f"{col}_lo"], s[f"{col}_hi"] = D.strat_boot(v, ng)
        for G in sorted(set(ng)):
            s[f"mac_mean_Ng{G}"] = float(np.mean([r["mac_mean"] for r in g if r["Ng"] == G]))
            s[f"freq_mae_hz_Ng{G}"] = float(np.mean([r["freq_mae_hz"] for r in g if r["Ng"] == G]))
        s["fwd_ms_median"] = float(np.median(D.num(g, "fwd_ms")))
        s["boot"] = f"structures within Ng, {D.BOOT_N} replicates, seed {D.BOOT_SEED}"
        out.append(s)
    return out


COLS = [f"mac_{m}" for m in MODES] + ["mac_mean", "freq_mae_hz"]


def seed_table(summ: list[dict]) -> list[dict]:
    """Spread over the training seeds of each group: mean, SD (ddof 1), min, max of the per-run test-set means."""
    out = []
    for grp in sorted({(s["group"], s["ckpt"], s["test_set"]) for s in summ}):
        ss = [s for s in summ if (s["group"], s["ckpt"], s["test_set"]) == grp]
        r = {"group": grp[0], "ckpt": grp[1], "test_set": grp[2], "n_seeds": len(ss),
             "seeds": ";".join(str(s["seed"]) for s in ss)}
        for c in COLS:
            v = np.array([s[c] for s in ss])
            r[c], r[f"{c}_sd"], r[f"{c}_min"], r[f"{c}_max"] = float(v.mean()), D.sd(v), float(v.min()), float(v.max())
        out.append(r)
    return out


def group_summary(rows: list[dict]) -> list[dict]:
    """Per group: each structure's metric averaged over the group's seeds, then the stratified structure bootstrap."""
    out = []
    for grp in sorted({(r["group"], r["ckpt"], r["test_set"]) for r in rows}):
        g = [r for r in rows if (r["group"], r["ckpt"], r["test_set"]) == grp]
        samples = sorted({r["sample"] for r in g})
        seeds = sorted({r["seed"] for r in g}, key=lambda x: (x is None, x))
        ng = np.array([D.sample_ng(s) for s in samples])
        r0 = {"group": grp[0], "ckpt": grp[1], "test_set": grp[2], "n_structures": len(samples), "n_seeds": len(seeds)}
        for c in COLS:
            tab = {(r["sample"], r["seed"]): float(r[c]) for r in g}
            v = np.array([np.mean([tab[(s, sd_)] for sd_ in seeds if (s, sd_) in tab]) for s in samples])
            r0[c] = float(v.mean())
            r0[f"{c}_lo"], r0[f"{c}_hi"] = D.strat_boot(v, ng)
        out.append(r0)
    return out


def resolve_nets(a) -> list[str]:
    if a.nets:
        return list(a.nets)
    if a.group in ("t28mask", "t28mock"):
        return [n for n in D.t28_group_names(a.group) if (D.default_run_root(n) / n / "checkpoints" / "best_model.pt").exists()]
    if a.group and a.group.startswith("t27"):                 # T27 (2026-12-02): T27 names, reused runs included
        def done(n):
            try:
                return (D.resolve_run(n) / "checkpoints" / "best_model.pt").exists()
            except FileNotFoundError:
                return False
        return [n for n in D.t27_group_names(a.group) if done(n)]
    if a.group:
        root = D.runs_root()
        pref = {"main": "t25_main_", "sweep": "t25_sweep_", "ec04": "t25_ec04_", "mask": "t25_mask_",
                "maskflag": "t25_maskflag_", "mock": "t25m_", "arch": "t25_arch_"}[a.group]
        return sorted(p.name for p in root.glob(pref + "*") if (p / "checkpoints" / "best_model.pt").exists())
    raise SystemExit("give --nets or --group")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--nets", nargs="+", default=None)
    ap.add_argument("--group", choices=["main", "sweep", "ec04", "mask", "maskflag", "mock", "arch", *T27_GROUPS, "t28mask", "t28mock"], default=None)
    ap.add_argument("--test-set", default="paper_varexc", help="d_common.test_sets() name or a folder of samples")
    ap.add_argument("--split", choices=["test", "val"], default="test",
                    help="val: score each network on its own validation structures (learning curve; --test-set ignored)")
    ap.add_argument("--ckpts", nargs="+", default=list(D.CKPTS))
    ap.add_argument("--label-set", default="v2", choices=["orig", "v2"],
                    help="labels of the test structures (default v2; orig for archived stand-in networks)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None, help="first K structures (smoke only)")
    ap.add_argument("--tag", default="", help="suffix of the output folder (several network lists on one set)")
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--results", choices=["T25", "T26", "T27", "T28"], default="T25",
                    help="T26: write to results/T26_ablation/score/<set><tag> (T26 networks); T27: results/T27_downstream_orient/...")
    a = ap.parse_args()
    D.set_mock(a.mock)
    if a.results == "T26":
        D.out_dir = D.t26_out_dir
    if a.results == "T27":
        D.use_t27_results()
        if a.mock:
            a.nets = a.nets or t27_mock_nets()
    if a.results == "T28":
        D.use_t28_results()
        if a.mock:
            a.nets = a.nets or D.t28_group_names("t28mock")
    if a.mock:
        if a.test_set.startswith("T24") and a.results != "T27":
            raise SystemExit("--mock never reads the sealed T24 sets")
        a.nets = a.nets or ["ec_t22_K1_cohorient_signinv_N600_s123", "ec_t22_K1_cohorient_signinv_N600_s124",
                            "ec_t22_K1_orient_signinv_N600_s123", "t25m_ec04_real_orient_N100_s123"]
        a.limit = a.limit or 8
        a.ckpts = ["best_model", "best_shape_model", "last_model"]
    nets = resolve_nets(a)
    if a.split == "val":
        out = D.out_dir(f"score/val{a.tag}")
        rows = run_and_write(nets, "val", out, tuple(a.ckpts), a.label_set, a.limit, a.workers, a.mock)
        D.write_csv(out / "val_curve.csv", val_curve(summarise(rows)))
        return 0
    out = D.out_dir(f"score/{a.test_set}{a.tag}")
    run_and_write(nets, a.test_set, out, tuple(a.ckpts), a.label_set, a.limit, a.workers, a.mock)
    return 0


def score_many(nets: list[str], test_set: str, ckpts: tuple, label_set: str, limit: int | None, preds: Path | None,
               workers: int, mock: bool) -> tuple[list[dict], list[str]]:
    t0 = time.time()
    tasks = [(n, test_set, tuple(ckpts), label_set, limit, str(preds) if preds else None, mock) for n in nets]
    rows, notes = [], []
    with ProcessPoolExecutor(max_workers=max(1, min(workers, len(tasks)))) as ex:   # a fresh pool per call
        for res in ex.map(score_task, tasks):
            rows += res["rows"]
            notes += res["notes"]
            D.DROPPED_NO_LABEL.update(res.get("dropped", {}))
            for ck in res["info"]:
                rr = [x for x in res["rows"] if x["ckpt"] == ck]
                D.log(f"[score] {test_set:<18} {rr[0]['run']:<42} {ck:<17} MAC {np.mean([x['mac_mean'] for x in rr]):.4f} "
                      f"f-MAE {np.mean([x['freq_mae_hz'] for x in rr]):.3f} Hz  ({time.time() - t0:.0f} s)")
    return rows, notes


def run_and_write(nets: list[str], test_set: str, out: Path, ckpts: tuple, label_set: str, limit: int | None,
                  workers: int, mock: bool) -> list[dict]:
    t0 = time.time()
    rows, notes = score_many(nets, test_set, ckpts, label_set, limit, out / "preds", workers, mock)
    for n in notes:
        D.log(f"[note] {n}")
    if not rows:
        raise SystemExit("nothing scored")
    summ = summarise(rows)
    D.write_csv(out / "per_sample.csv.gz", rows)
    D.write_csv(out / "summary.csv", summ)
    D.write_csv(out / "seed_table.csv", seed_table(summ))
    if test_set != "val":                     # own validation sets differ between seeds: no seed-averaged structure table
        D.write_csv(out / "group_summary.csv", group_summary(rows))
    D.write_json(out / "meta.json", {
        "test_set": test_set, "nets": nets, "ckpts": list(ckpts), "label_set": label_set,
        "n_structures": len({r["sample"] for r in rows}),
        "n_dropped_no_label": sum(len(v) for v in D.DROPPED_NO_LABEL.values()),
        "dropped_no_label": {k: v for k, v in D.DROPPED_NO_LABEL.items() if v},
        "node_modes": sorted({r["node_mode"] for r in rows}),
        "torch_threads": D.THREADS, "bootstrap": {"unit": "test structure", "stratum": "Ng", "replicates": D.BOOT_N, "seed": D.BOOT_SEED,
                                                  "interval": "percentile 95 %"},
        "seed_spread": "SD ddof 1 over the training seeds of each group (seed_table.csv), separate from the bootstrap",
        "notes": notes, "mock": mock, "wall_s": round(time.time() - t0, 1)})
    D.log(f"wrote {out}  ({len(rows)} rows, {time.time() - t0:.0f} s)")
    return rows


if __name__ == "__main__":
    sys.exit(main())
