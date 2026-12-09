"""Resumable trainer for every network in this repository (and, through jobs(), the archived paper's).

    python pipeline/fr_train.py --job edgegat_N600 [--threads 4]     # a registered (paper) job
    fr_train.train(Job(...), pools=[...], ...)                         # what the stage wrappers call

Since the 2026-11-24 restructure, what the archive installed in memory before calling main() is code:
the sign-invariant loss and the node input (Job.shape_loss, Job.node_feature_mode), the 802-d and
orientation edge modes (library), and several excitation records per structure (train(pools=...),
records.py).  Each run's config.json and run_summary.json record all of them.

It reproduces `EdgeGATConv_Modal_GNN.train_one_run` and
`GraphSAGE_Modal_GNN.train_one_run` epoch for epoch - the same dataset classes,
loaders, model, optimiser, loss, logging and best-model rule, all imported from
those modules - with three deliberate differences:

 1. **Explicit file lists.**  The train/validation structures come from the
    manifests written by s2_make_splits.py, instead of `sorted(glob)[:max_samples]`
    followed by a random split.  That is what makes the sweep balanced across
    girder counts and nested in N (the first-N-files rule is how the old sweep
    ended up training N <= 2000 on two-girder decks only).
 2. **Resume.**  Every `--resume-every` epochs the model, optimiser, all RNG
    states and the history are written atomically to checkpoints/resume.pt.  A
    run that is interrupted continues from there; on CPU the continuation is
    bit-identical to an uninterrupted run (checked by s3_check_trainer.py).
 3. **No test scoring here.**  Training ends with best_model.pt, last_model.pt,
    training_history.csv and run_summary.json.  Every test number is produced
    later by s4_indomain.py, on CPU, from best_model.pt - one inference path for
    every run, whichever device trained it.

A run is complete when run_summary.json exists.

Additions of 2026-11-26 (T23 / downstream re-run; bookkeeping and an opt-in label hook, no change to the
training arithmetic - tools/verify_training.py still reproduces the archived histories number for number):
  * Job.label_set "orig" (default: the stored labels) | "v2" (the Ng = 2 balcony relabel, label_sets.py),
    applied to the training pools and the validation set alike; recorded in config.json / run_summary.json
    (pipeline_options.label_set).  EdgeGAT; since 2026-11-30 (T25 architecture x edge-input jobs) GraphSAGE too
    (GraphSAGE_Modal_GNN.LABEL_SET / Phase1NPZDataset(label_set=...); "orig" is the unchanged path).
  * checkpoints/best_shape_model.pt: lowest validation shape loss (strict <), beside best_model.pt (lowest
    total loss, unchanged) and last_model.pt; its value and epoch are in the resume state (read with .get, so
    older resume states load) and in run_summary.json (best_shape_epoch, best_val_loss_shape).
  * epoch_times.csv (epoch, epoch_time_s, wall_s) beside training_history.csv, one row per epoch as it ends.

Addition of 2026-11-27 (T25 zero-amplitude diagnostic; "signinv" and "mse" runs are bit-identical to before):
  * Job.shape_loss "signinv_amp": plain sign-invariant shape loss + lambda x mean over graphs and modes of
    relu(tau - ||p|| / ||y||)^2 (GraphSAGE_Modal_GNN.amp_penalty).  The run TRAINS and VALIDATES on the composite
    (history train/val_loss_total, best_model.pt), while train/val_loss_shape stay the plain sign-invariant loss, so
    best_shape_model.pt and run_summary best_val_loss_shape are comparable with every other run.  Extra history columns
    train_loss_amp / val_loss_amp hold the lambda-weighted penalty (total = shape + amp + 0.25 x freq); config.json
    pipeline_options records amp_lambda, amp_tau, amp_form.

Addition of 2026-12-01 (T26; no change to the training arithmetic): Job.extra["record"] (a dict, e.g. split_draw,
training_seed, t26_kind) is written into pipeline_options (config.json) and run_summary.json, so a run whose training
seed and split draw are chosen separately records both.  GraphSAGE and EdgeGAT gained the edge modes cpsd_real /
cpsd_mag (GraphSAGE also cpsd_real_orient / cpsd_mag_orient) in their libraries.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import fr_common as C


@dataclass(frozen=True)
class Job:
    name: str
    arch: str                     # "edgegat" | "graphsage"
    n: int                        # population size the manifests were cut for
    edge_feature_mode: str        # edgegat: cpsd_full | cpsd_full_orient | geom_orient | zero ;
                                  # graphsage: zero | cpsd | cpsd_full | geom_orient | cpsd_full_orient | geom
                                  # (all library modes since the 2026-11-24 restructure)
    shape_target_mode: str = "signed"
    epochs: int = C.EPOCHS
    seed: int = C.SEED
    note: str = ""
    extra: dict = field(default_factory=dict, compare=False, hash=False)
    shape_loss: str = "mse"       # "mse" | "signinv" (GraphSAGE_Modal_GNN.signinv_shape_loss) | "signinv_amp" (T25 diagnostic:
                                  # + amp_lambda x amplitude hinge; Job.extra["amp_lambda"/"amp_tau"], default gs.AMP_LAMBDA/AMP_TAU)
    node_feature_mode: str = "psd"  # "psd" | "amp" | "psd_mask" (EdgeGATConv_Modal_GNN.NODE_FEATURE_MODES)
    label_set: str = "orig"       # "orig" | "v2" (label_sets.py, T23): the labels training and validation read


def jobs() -> dict[str, Job]:
    out: dict[str, Job] = {}
    for n in C.SWEEP_N:
        out[C.sweep_run_name(n)] = Job(C.sweep_run_name(n), "edgegat", n, "cpsd_full",
                                       note="population-size sweep; N=600 is the paper's main network")
    # (That note is what the stored run_summary.json files carry: the main network was
    # N = 600 when they were trained.  Since 2026-09-28 it is fr_common.MAIN_N = 2000.)
    # Architecture ablation at N = 600 (fr_common.ABLATION_N).  The EdgeGAT arm IS
    # edgegat_N600: same data, split, seed and epochs.
    out["graphsage_noedge_signed_N600"] = Job("graphsage_noedge_signed_N600", "graphsage", 600, "zero",
                                              note="node PSD only, no edge information")
    out["graphsage_cpsd8_signed_N600"] = Job("graphsage_cpsd8_signed_N600", "graphsage", 600, "cpsd",
                                             note="scalar CPSD edges (8-d), no frequency-resolved phase")
    # (That note is also stored in its run_summary.json.  The 8 features are in fact the
    # complex coherency, Re and Im, at the four FE-matched modal frequencies - phase at the
    # modes, not across the band.)
    # Added 2026-09-28 with the author, so that architecture and edge feature are each
    # varied alone: GraphSAGE on EdgeGAT's own 800-d input, and EdgeGAT on geometry only.
    out["graphsage_cpsdfull_signed_N600"] = Job("graphsage_cpsdfull_signed_N600", "graphsage", 600, "cpsd_full",
                                                note="full-spectrum complex coherency edges (800-d), "
                                                     "the EdgeGAT arm's own input")
    out["edgegat_geomorient_N600"] = Job("edgegat_geomorient_N600", "edgegat", 600, "geom_orient",
                                         note="edge orientation only (cos, sin of the edge angle), no phase")
    # Added 2026-09-29, completing the grid: each layer x {no edge features, orientation,
    # full coherency}.
    out["graphsage_geomorient_signed_N600"] = Job("graphsage_geomorient_signed_N600", "graphsage", 600,
                                                  "geom_orient",
                                                  note="edge orientation only (cos, sin of the edge angle), no phase")
    out["edgegat_noedge_N600"] = Job("edgegat_noedge_N600", "edgegat", 600, "zero",
                                     note="no edge information: constant (zero) edge features")
    return out


# The previous ablation's fourth row (GraphSAGE, geometric edges, absolute targets,
# "context only, not comparable") cannot run on this population, so it is not a job.
UNRUNNABLE = {
    "graphsage_geom_abs_N600": (
        "Fails before training: GraphSAGEEdgeWeighted passes the learned edge weight through "
        "sigmoid and EdgeWeightNorm(norm='both'), which rejects a zero weight. edge_attr_geom is the "
        "raw edge length in mm; the new pool's two-girder decks carry full-length diagonal braces of "
        "19.4-19.9 m, and at initialisation (seed 123) 5 of the 508 N = 600 training decks already "
        "give a pre-sigmoid value near -90, which is exactly 0 in float32. The previous pool had no "
        "two-girder decks (longest edge 9.6 m). Same failure class as the signed geometry arm the "
        "previous ablation reported; not forced to run by changing the architecture or the feature."),
}


def manifest_paths(n: int) -> tuple[Path, Path]:
    return C.SPLITS / f"N{n}_train.txt", C.SPLITS / f"N{n}_val.txt"


def main() -> int:
    """CLI for the registered jobs (the archived paper's networks).  Every other network is trained by a
    stage wrapper calling train() with its own Job."""
    ap = argparse.ArgumentParser(description="Resumable trainer.")
    ap.add_argument("--job", required=True, choices=sorted(jobs()))
    ap.add_argument("--threads", type=int, default=None, help="torch intra-op threads")
    ap.add_argument("--resume-every", type=int, default=25)
    ap.add_argument("--epochs", type=int, default=None, help="override (tests only)")
    ap.add_argument("--run-root", type=Path, default=C.RUNS, help="override (tests only)")
    ap.add_argument("--train-list", type=Path, default=None, help="override (tests only)")
    ap.add_argument("--val-list", type=Path, default=None, help="override (tests only)")
    ap.add_argument("--pool", type=Path, default=None, help="override the sample folder (tests only)")
    ap.add_argument("--stop-after", type=int, default=None,
                    help="exit after this many epochs in this invocation (resume tests only)")
    args = ap.parse_args()
    return train(jobs()[args.job], threads=args.threads, resume_every=args.resume_every, epochs=args.epochs,
                 run_root=args.run_root, train_list=args.train_list, val_list=args.val_list, pool=args.pool,
                 stop_after=args.stop_after)


def train(job: Job, *, threads: int | None = None, resume_every: int = 25, epochs: int | None = None,
          run_root: Path = C.RUNS, train_list: Path | None = None, val_list: Path | None = None,
          pool: Path | None = None, pools: list[Path] | None = None, epoch_seed: int | None = None,
          stop_after: int | None = None) -> int:
    """Train one job; resumable; returns 0.

    pool    the folder the manifests' file names are read from (default: the population)
    pools   record pools: pools[0] is `pool`, pools[1:] hold the same structures under other excitation
            records; each epoch draws one record per structure (records.py).  None = one record.
            (Archive: k_train.install_augmentation, installed in memory before fr_train.main().)
    The job's shape_loss and node_feature_mode, and the record pools, are written to config.json and
    run_summary.json.
    """
    if pools is not None:
        pools = [Path(p) for p in pools]
        pool = pools[0] if pool is None else Path(pool)
        if Path(pool).resolve() != pools[0].resolve():
            raise ValueError(f"pool {pool} must be pools[0] {pools[0]}")
    args = argparse.Namespace(threads=threads, resume_every=resume_every, epochs=epochs, run_root=Path(run_root),
                              train_list=train_list, val_list=val_list, pool=pool, stop_after=stop_after)
    if args.threads:
        os.environ.setdefault("OMP_NUM_THREADS", str(args.threads))
        os.environ.setdefault("MKL_NUM_THREADS", str(args.threads))

    import numpy as np
    import torch
    import torch.nn as nn
    from dgl.dataloading import GraphDataLoader

    import GraphSAGE_Modal_GNN as gs
    import EdgeGATConv_Modal_GNN as eg
    import records as R

    if args.threads:
        torch.set_num_threads(int(args.threads))
    C.keep_awake()
    DEVICE = gs.DEVICE
    if job.shape_loss not in gs.SHAPE_LOSSES:
        raise ValueError(f"{job.name}: shape_loss {job.shape_loss!r} not in {gs.SHAPE_LOSSES}")
    if job.node_feature_mode != "psd" and job.arch != "edgegat":
        raise ValueError(f"{job.name}: node_feature_mode {job.node_feature_mode!r} is an EdgeGAT option")
    eg.set_node_feature_mode(job.node_feature_mode)
    eg.set_label_set(job.label_set)
    gs.set_label_set(job.label_set)        # T25 (2026-11-30): GraphSAGE has the label hook too (default "orig": unchanged)
    epoch_seed = R.EPOCH_SEED if epoch_seed is None else int(epoch_seed)

    epochs = int(args.epochs or job.epochs)
    pool = Path(args.pool) if args.pool else C.POP_BROADBAND
    tr_m, va_m = manifest_paths(job.n)
    tr_m, va_m = (args.train_list or tr_m), (args.val_list or va_m)

    def resolve(m: Path) -> list[Path]:
        names = [s.strip() for s in Path(m).read_text(encoding="utf-8").splitlines() if s.strip()]
        paths = [pool / nm for nm in names]
        missing = [p for p in paths if not p.exists()]
        if missing:
            raise FileNotFoundError(f"{len(missing)} manifest entries missing, e.g. {missing[0]}")
        return paths

    train_paths, val_paths = resolve(tr_m), resolve(va_m)

    run_dir = Path(args.run_root) / job.name
    ckpt_dir = run_dir / "checkpoints"
    ctx = gs.RunContext(run_dir=run_dir, checkpoints_dir=ckpt_dir,
                        eval_dir=run_dir / "evaluation", predictions_dir=run_dir / "evaluation" / "test_predictions")
    if (run_dir / "run_summary.json").exists():
        print(f"[skip] {job.name}: already complete")
        return 0
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    resume_path = ckpt_dir / "resume.pt"

    # ---- build exactly as the canonical train_one_run does ------------------------------
    if job.arch == "edgegat":
        cfg = eg.TrainingConfig(
            dataset_root=pool, run_root=Path(args.run_root), run_name=job.name, epochs=epochs,
            batch_size=16, hidden_dim=32, edge_hidden_dim=32, num_layers=3, num_heads=4,
            dropout=0.1, attn_dropout=0.1, lr=1e-3, weight_decay=1e-4, seed=job.seed,
            split_seed=C.SPLIT_SEED, max_samples=None, train_frac=C.TRAIN_FRAC,
            val_frac=round(1.0 - C.TRAIN_FRAC, 10), test_frac=0.0, normalize_inputs=False,
            shape_target_mode=job.shape_target_mode, edge_feature_mode=job.edge_feature_mode,
            freq_loss_weight=0.25, disable_freq_multitask=False, enable_freq_multitask=True)
        gs._validate_split_fractions(cfg.train_frac, cfg.val_frac, cfg.test_frac)
        gs.set_global_seed(cfg.seed)
        ds_kw = dict(edge_feature_mode=cfg.edge_feature_mode, shape_target_mode=cfg.shape_target_mode,
                     expected_n_modes=cfg.expected_n_modes_out)
        if pools is not None:
            # the epoch the record draw starts from: that of the resume state, read again below
            start_peek = (int(torch.load(resume_path, map_location="cpu", weights_only=False)["epoch_completed"]) + 1
                          if resume_path.exists() else 0)
            train_set = R.build_variant_set(eg.Phase2AEdgeDataset, train_paths, pools, run_dir=run_dir,
                                            start_epoch=start_peek, epoch_seed=epoch_seed, **ds_kw)
        else:
            train_set = eg.Phase2AEdgeDataset(train_paths, **ds_kw)
        val_set = eg.Phase2AEdgeDataset(val_paths, **ds_kw)
        cfg.node_feat_dim = int(train_set.node_feat_dim or 0)
        cfg.edge_feat_dim = int(train_set.edge_feat_dim or 0)
        freq_stats = gs.compute_frequency_normalization_stats(train_set.labels, eps=cfg.freq_std_eps)
        loader_cls = R.EpochLoader if pools is not None else GraphDataLoader
        train_loader = loader_cls(train_set, batch_size=cfg.batch_size, shuffle=True, drop_last=False)
        val_loader = GraphDataLoader(val_set, batch_size=cfg.batch_size, shuffle=False, drop_last=False)
        model = eg.EdgeGATModalGNN(
            node_feat_dim=cfg.node_feat_dim, edge_feat_dim=cfg.edge_feat_dim, hidden_dim=cfg.hidden_dim,
            edge_hidden_dim=cfg.edge_hidden_dim, num_layers=cfg.num_layers, num_heads=cfg.num_heads,
            dropout=cfg.dropout, attn_dropout=cfg.attn_dropout, n_modes_out=cfg.expected_n_modes_out,
            allow_zero_in_degree=cfg.allow_zero_in_degree).to(DEVICE)
        opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
        move_batch = True
        n_epoch_field = cfg.epochs
        seed_field = cfg.seed
    elif job.arch == "graphsage":
        cfg = gs.TrainingConfig(
            data_source="phase1_npz", phase1_dir=pool, runs_dir=Path(args.run_root), run_name=job.name,
            expected_n_freq=400, expected_n_modes_out=4, batch_size=16, n_epoch=epochs, lr=1e-3,
            train_fraction=C.TRAIN_FRAC, val_fraction=round(1.0 - C.TRAIN_FRAC, 10), test_fraction=0.0,
            seed=job.seed, max_samples=None, enable_freq_multitask=True, freq_loss_weight=0.25,
            show_plot=False, edge_feature_mode=job.edge_feature_mode,
            shape_target_mode=job.shape_target_mode,
            edge_feat_dim=gs._edge_feature_dim_for_mode(job.edge_feature_mode))
        gs._validate_split_fractions(cfg.train_fraction, cfg.val_fraction, cfg.test_fraction)
        gs.set_global_seed(cfg.seed)
        if pools is not None:
            # record pools for GraphSAGE (T21): the same draw as the EdgeGAT branch (records.py)
            start_peek = (int(torch.load(resume_path, map_location="cpu", weights_only=False)["epoch_completed"]) + 1
                          if resume_path.exists() else 0)
            train_set = R.build_variant_set(gs.Phase1NPZDataset, train_paths, pools, run_dir=run_dir,
                                            start_epoch=start_peek, epoch_seed=epoch_seed,
                                            expected_n_freq=cfg.expected_n_freq,
                                            expected_n_modes=cfg.expected_n_modes_out,
                                            edge_feature_mode=cfg.edge_feature_mode,
                                            shape_target_mode=cfg.shape_target_mode)
        else:
            train_set = gs.Phase1NPZDataset(train_paths, cfg.expected_n_freq, cfg.expected_n_modes_out,
                                            edge_feature_mode=cfg.edge_feature_mode,
                                            shape_target_mode=cfg.shape_target_mode)
        val_set = gs.Phase1NPZDataset(val_paths, cfg.expected_n_freq, cfg.expected_n_modes_out,
                                      edge_feature_mode=cfg.edge_feature_mode,
                                      shape_target_mode=cfg.shape_target_mode)
        freq_stats = gs.compute_frequency_normalization_stats(train_set.labels, eps=cfg.freq_std_eps)
        loader_cls = R.EpochLoader if pools is not None else GraphDataLoader
        train_loader = loader_cls(train_set, batch_size=cfg.batch_size, shuffle=cfg.shuffle_train,
                                  drop_last=False)
        val_loader = GraphDataLoader(val_set, batch_size=cfg.batch_size, shuffle=False, drop_last=False)
        model = gs.ModalGNN(n_freq=cfg.expected_n_freq, n_modes_out=cfg.expected_n_modes_out,
                            enc_hid=cfg.enc_hid, enc_out=cfg.enc_out, gnn_hid=cfg.gnn_hid,
                            gnn_out=cfg.gnn_out, dec_hid=cfg.dec_hid,
                            edge_feat_dim=cfg.edge_feat_dim).to(DEVICE)
        opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
        move_batch = False                         # Phase1NPZDataset already put every graph on DEVICE
        n_epoch_field = cfg.n_epoch
        seed_field = cfg.seed
    else:
        raise ValueError(job.arch)

    loss_fn = nn.MSELoss()
    gs._save_run_config(ctx, cfg)
    options = {"shape_loss": job.shape_loss, "node_feature_mode": job.node_feature_mode,
               "record_pools": [str(p) for p in pools] if pools is not None else None,
               "epoch_seed": epoch_seed if pools is not None else None,
               "label_set": job.label_set}
    # T26 (2026-12-01, additive): bookkeeping a job asks to have recorded (Job.extra["record"], e.g. split_draw, training_seed);
    # written to config.json pipeline_options and run_summary.json.  No effect on training; absent for every earlier job.
    for k, v in ((job.extra or {}).get("record") or {}).items():
        if k in options:
            raise ValueError(f"{job.name}: Job.extra['record'] key {k!r} would overwrite a pipeline option")
        options[k] = v
    # signinv_amp (T25 diagnostic): lambda / tau from Job.extra (default the module's), recorded; amp_out collects the
    # weighted penalty of each batch.  For every other shape loss amp_out is None and amp_kw() adds no keyword.
    amp_out = None
    amp_cfg: dict = {}
    if job.shape_loss == "signinv_amp":
        amp_cfg = {"amp_lambda": float((job.extra or {}).get("amp_lambda", gs.AMP_LAMBDA)),
                   "amp_tau": float((job.extra or {}).get("amp_tau", gs.AMP_TAU))}
        options.update({**amp_cfg, "amp_form": "signinv + lambda * mean_{graphs,modes} relu(tau - ||p||/||y||)^2"})
        amp_out = {}

    def amp_kw(out):
        return {} if out is None else {"amp_out": out, **amp_cfg}

    cfg_path = run_dir / "config.json"
    cfg_json = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
    cfg_path.write_text(json.dumps({**cfg_json, "pipeline_options": options}, indent=2, sort_keys=True),
                        encoding="utf-8")
    gs._save_split_artifacts(ctx, gs.SplitArtifacts(
        train_ids=[p.name for p in train_paths], val_ids=[p.name for p in val_paths],
        test_ids=[s.strip() for s in (C.SPLITS / "test.txt").read_text(encoding="utf-8").splitlines()
                  if s.strip()] if (C.SPLITS / "test.txt").exists() else []))
    gs._save_frequency_normalization(ctx, freq_stats, cfg)

    history: list[dict] = []
    best_val_loss, best_epoch, start_epoch, elapsed_before = float("inf"), -1, 0, 0.0
    # best_shape_model.pt: lowest validation SHAPE loss (strict <), beside best_model.pt (total loss, unchanged).
    # Bookkeeping only - no RNG draw, no change to the training arithmetic.
    best_val_shape, best_shape_epoch = float("inf"), -1
    if resume_path.exists():
        # map to CPU: the RNG states must stay CPU ByteTensors; load_state_dict
        # copies weights and optimiser moments onto the parameters' own device.
        st = torch.load(resume_path, map_location="cpu", weights_only=False)
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        history = list(st["history"])
        best_val_loss, best_epoch = float(st["best_val_loss"]), int(st["best_epoch"])
        # resume states written before 2026-11-26 carry no shape-best: it then restarts at this epoch
        best_val_shape = float(st.get("best_val_shape", float("inf")))
        best_shape_epoch = int(st.get("best_shape_epoch", -1))
        start_epoch = int(st["epoch_completed"]) + 1
        elapsed_before = float(st.get("elapsed_s", 0.0))
        torch.set_rng_state(st["torch_rng"])
        if st.get("cuda_rng") is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(st["cuda_rng"])
        np.random.set_state(st["np_rng"])
        random.setstate(st["py_rng"])
        if int(st.get("threads", torch.get_num_threads())) != torch.get_num_threads():
            print(f"[warn] resumed with {torch.get_num_threads()} threads, saved with {st.get('threads')}"
                  " - CPU results may differ in the last bits")
        if str(st.get("device")) != str(DEVICE):
            raise RuntimeError(f"resume state is from {st.get('device')}, this process is on {DEVICE}")
        print(f"[resume] {job.name}: continuing after epoch {start_epoch - 1} "
              f"(best so far {best_val_loss:.6e} @ {best_epoch})")

    print(f"[train] {job.name}: arch={job.arch} edge={job.edge_feature_mode} target={job.shape_target_mode} "
          f"N={job.n} train={len(train_set)} val={len(val_set)} epochs={epochs} device={DEVICE} "
          f"threads={torch.get_num_threads()}", flush=True)

    def save_resume(epoch_completed: int, elapsed: float) -> None:
        state = {"epoch_completed": epoch_completed, "model": model.state_dict(), "opt": opt.state_dict(),
                 "history": history, "best_val_loss": best_val_loss, "best_epoch": best_epoch,
                 "best_val_shape": best_val_shape, "best_shape_epoch": best_shape_epoch,
                 "torch_rng": torch.get_rng_state(),
                 "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                 "np_rng": np.random.get_state(), "py_rng": random.getstate(),
                 "threads": torch.get_num_threads(), "device": str(DEVICE), "elapsed_s": elapsed}
        tmp = resume_path.with_suffix(".tmp")
        torch.save(state, tmp)
        os.replace(tmp, resume_path)

    # epoch_times.csv (epoch, epoch_time_s, wall_s): one row per epoch, appended as it ends.  wall_s is the
    # run's cumulative training time (as train_time_s).  On resume, rows after the resumed epoch (written by the
    # interrupted process past its last resume state) are dropped, so every epoch appears once.
    times_path = run_dir / "epoch_times.csv"
    kept = []
    if times_path.exists():
        import csv as _csv
        kept = [r for r in _csv.DictReader(times_path.open(encoding="utf-8")) if int(r["epoch"]) < start_epoch]
    with times_path.open("w", encoding="utf-8", newline="") as fh:
        fh.write("epoch,epoch_time_s,wall_s\n")
        for r in kept:
            fh.write(f"{r['epoch']},{r['epoch_time_s']},{r['wall_s']}\n")

    t0 = time.time()
    ran = 0
    for epoch in range(start_epoch, epochs):
        t_epoch = time.time()
        model.train()
        tr_tot = tr_shape = tr_freq = tr_mae = tr_amp = 0.0
        for g_batch, freq_target_hz in train_loader:
            if move_batch:
                g_batch = g_batch.to(DEVICE)
            freq_target_hz = freq_target_hz.to(DEVICE)
            outputs = model(g_batch, g_batch.ndata["x"], g_batch.edata["edge_x"])
            loss_total, loss_shape, loss_freq, pred_freq_hz = gs._compute_multitask_loss(
                outputs, g_batch.ndata["y"], freq_target_hz, loss_fn=loss_fn,
                enable_freq_multitask=True, freq_loss_weight=cfg.freq_loss_weight, freq_stats=freq_stats,
                shape_loss=job.shape_loss, batch_num_nodes=g_batch.batch_num_nodes(), **amp_kw(amp_out))
            opt.zero_grad()
            loss_total.backward()
            opt.step()
            tr_tot += float(loss_total.detach().item())
            tr_shape += float(loss_shape.detach().item())
            tr_freq += float(loss_freq.detach().item())
            if amp_out is not None:
                tr_amp += float(amp_out["amp"].item())
            if pred_freq_hz is not None:
                tr_mae += float(torch.mean(torch.abs(pred_freq_hz - freq_target_hz)).detach().item())
        nb = max(1, len(train_loader))
        tr_tot, tr_shape, tr_freq, tr_mae = tr_tot / nb, tr_shape / nb, tr_freq / nb, tr_mae / nb

        model.eval()
        va_tot = va_shape = va_freq = va_mae = va_amp = 0.0
        with torch.no_grad():
            for g_batch, freq_target_hz in val_loader:
                if move_batch:
                    g_batch = g_batch.to(DEVICE)
                freq_target_hz = freq_target_hz.to(DEVICE)
                outputs = model(g_batch, g_batch.ndata["x"], g_batch.edata["edge_x"])
                loss_total, loss_shape, loss_freq, pred_freq_hz = gs._compute_multitask_loss(
                    outputs, g_batch.ndata["y"], freq_target_hz, loss_fn=loss_fn,
                    enable_freq_multitask=True, freq_loss_weight=cfg.freq_loss_weight, freq_stats=freq_stats,
                    shape_loss=job.shape_loss, batch_num_nodes=g_batch.batch_num_nodes(), **amp_kw(amp_out))
                va_tot += float(loss_total.detach().item())
                va_shape += float(loss_shape.detach().item())
                va_freq += float(loss_freq.detach().item())
                if amp_out is not None:
                    va_amp += float(amp_out["amp"].item())
                if pred_freq_hz is not None:
                    va_mae += float(torch.mean(torch.abs(pred_freq_hz - freq_target_hz)).detach().item())
        nv = max(1, len(val_loader))
        va_tot, va_shape, va_freq, va_mae = va_tot / nv, va_shape / nv, va_freq / nv, va_mae / nv

        history.append({"epoch": epoch, "train_loss_total": tr_tot, "train_loss_shape": tr_shape,
                        "train_loss_freq": tr_freq, "train_freq_mae_hz": tr_mae,
                        "val_loss_total": va_tot, "val_loss_shape": va_shape, "val_loss_freq": va_freq,
                        "val_freq_mae_hz": va_mae, "n_train_samples": len(train_set),
                        "n_val_samples": len(val_set), "batch_size": cfg.batch_size, "seed": seed_field,
                        "learning_rate": cfg.lr, "n_epochs": n_epoch_field})
        if amp_out is not None:
            history[-1].update({"train_loss_amp": tr_amp / nb, "val_loss_amp": va_amp / nv})
        if epoch % 25 == 0 or epoch == epochs - 1:
            print(f"epoch {epoch:4d} | train total {tr_tot:.6e} shape {tr_shape:.6e} freq {tr_freq:.6e} "
                  f"freq_mae_hz {tr_mae:.6e} | valid total {va_tot:.6e} shape {va_shape:.6e} "
                  f"freq {va_freq:.6e} freq_mae_hz {va_mae:.6e} | best {best_epoch} "
                  f"| {time.time() - t0 + elapsed_before:.0f}s", flush=True)
        if va_tot < best_val_loss:
            best_val_loss, best_epoch = va_tot, epoch
            gs._save_checkpoint(ckpt_dir / "best_model.pt", model, cfg, epoch, tr_tot, va_tot,
                                freq_stats=freq_stats)
        if va_shape < best_val_shape:
            best_val_shape, best_shape_epoch = va_shape, epoch
            gs._save_checkpoint(ckpt_dir / "best_shape_model.pt", model, cfg, epoch, tr_tot, va_tot,
                                freq_stats=freq_stats)
        now = time.time()
        with times_path.open("a", encoding="utf-8", newline="") as fh:
            fh.write(f"{epoch},{now - t_epoch:.4f},{elapsed_before + now - t0:.4f}\n")
        ran += 1
        done = epoch + 1 == epochs
        if (epoch + 1) % args.resume_every == 0 or done or (args.stop_after and ran >= args.stop_after):
            save_resume(epoch, elapsed_before + time.time() - t0)
        if args.stop_after and ran >= args.stop_after and not done:
            print(f"[stop-after] {job.name}: stopped after epoch {epoch} (resume state saved)")
            return 0

    train_time_s = elapsed_before + time.time() - t0
    gs._save_checkpoint(ckpt_dir / "last_model.pt", model, cfg, epochs - 1,
                        float(history[-1]["train_loss_total"]), float(history[-1]["val_loss_total"]),
                        freq_stats=freq_stats)
    gs._save_training_history_csv(ctx, history)
    summary = {
        "job": job.name, "arch": job.arch, "n_population": job.n, "note": job.note,
        "edge_feature_mode": job.edge_feature_mode, "shape_target_mode": job.shape_target_mode,
        "dataset_root": str(pool), "train_manifest": str(tr_m), "val_manifest": str(va_m),
        "n_train_samples": len(train_set), "n_val_samples": len(val_set),
        "epochs": epochs, "seed": job.seed, "device": str(DEVICE), "threads": torch.get_num_threads(),
        "torch": torch.__version__, "python": sys.executable,
        "best_epoch": best_epoch, "best_val_loss": best_val_loss,
        "best_shape_epoch": best_shape_epoch, "best_val_loss_shape": best_val_shape,
        "final_train_loss_total": history[-1]["train_loss_total"],
        "final_val_loss_total": history[-1]["val_loss_total"],
        "train_time_s": train_time_s,
        "freq_mean_hz": freq_stats.freq_mean_hz.tolist(), "freq_std_hz": freq_stats.freq_std_hz.tolist(),
        "checkpoint_rule": "best_model.pt = lowest validation total loss (strict <), as in train_one_run",
        "checkpoint_rule_shape": "best_shape_model.pt = lowest validation shape loss (strict <)",
        **({"checkpoint_rule_note": "signinv_amp: best_model.pt = lowest validation COMPOSITE total (shape + amp + 0.25 freq); "
                                    "best_shape_model.pt / best_val_loss_shape use the plain sign-invariant shape loss"}
           if amp_out is not None else {}),
        **options,
    }
    (run_dir / "run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[done] {job.name}: best epoch {best_epoch}, best val {best_val_loss:.6e}, {train_time_s:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
