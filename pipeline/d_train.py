"""T25 - job definitions and scheduler for every network the downstream re-run trains.

    python tools/run_stage.py pipeline/d_train.py --list [--kind main sweep ec04 mask]
    python tools/run_stage.py pipeline/d_train.py --launch main sweep ec04 diag [--max-parallel 6] [--slots 3]
    python tools/run_stage.py pipeline/d_train.py --job t25_sweep_N600_s123            # one run in this process
    python tools/run_stage.py pipeline/d_train.py --collect                             # train_times.csv
    python tools/run_stage.py pipeline/d_train.py --mock                                # N = 100, 3 epochs, 1 seed, every job type

Jobs (d_common.all_jobs): the main network (N 2000, 5000 epochs, seeds 123-125, split draw 0 = data/splits_v2, pool
data/T13/trainval_N2000), the sweep (N 100..5000 x 1000 epochs x 3 seeds, seed s on split draw d_common.SPLIT_DRAW[s]
(123 -> data/splits_v2, 124 -> draw1, 125 -> draw2), pool data/T25_pool5000 for every N), and the EC-04 edge-input
ablation at N 600 x 1000 epochs x 3 seeds (the sweep's draws and pool) with edge inputs
    full (802-d)  = the sweep's N 600 networks (reused, never retrained)
    real_orient   cpsd_real_orient  real part of the coherency + orientation   402-d
    mag_orient    cpsd_mag_orient   coherency magnitude + orientation          402-d
    orient        geom_orient       orientation only                           2-d
The two new modes live in fr_edge_modes (install_t25_modes, in memory, in the training process).

Every job is fr_train.train(Job(arch="edgegat", shape_loss="signinv", node_feature_mode="psd", label_set=...),
pools=None): ONE own record per training structure, 2 torch threads, the paper's hyperparameters, resumable
(resume.pt every 25 epochs; a run is complete when run_summary.json exists).  fr_train writes best_model.pt,
last_model.pt and (WP-A) best_shape_model.pt and epoch_times.csv; train_time_s is in run_summary.json and
--collect tabulates it.

Added 2026-11-27 (kinds in d_common): sweep seeds 126-130 at N <= 1000 (`--launch sweep --seeds 126 127 128 129 130`), EC-04 at N = 1000
(`--launch ec04 --names <the nine t25_ec04_*_N1000_*>`; the N = 600 runs are skipped as complete anyway) and the zero-amplitude
diagnostics (`--launch diag`: t25_diag_amp_<run>, the shape loss "signinv_amp" = job.extra["shape_loss"]; amp lambda / tau are in
job.extra and config.json and are part of the resume check).  `--seeds` defaults to 123-130; the mask arms only ever see 123-125.

Scheduler: heaviest first; a job occupies d_common.JobSpec.weight "slots" (an N = 2000 network 1.0, N = 5000 2.5,
N <= 1000 0.25-0.5) of --slots (default 3, hard rule 5: at most three N = 2000 networks at once) and one of
--max-parallel processes.  Finished runs are skipped; a failed run is reported, not retried (re-launch resumes it).

Architecture x edge input (kind "arch", 2026-11-30; `--launch arch`, `--list --kind arch`): t25_arch_<gat|sage>_<none|orient|cohorient>_N2000_s<seed>,
five arms x seeds 123-125 = 15 jobs, the protocol of t25_sweep_N2000_s<seed> (N 2000, 1000 epochs, the seed's split draw, pool
data/T25_pool5000, v2 labels, sign-invariant loss).  The arm's model is job.extra["arch"] ("edgegat" | "graphsage": fr_train's two branches;
GraphSAGE = GraphSAGE_Modal_GNN.ModalGNN, edges enter through an edge MLP -> one sigmoid weight per edge -> EdgeWeightNorm).  Edge modes:
none = "zero" (constant 2-d zero vector), orient = geom_orient (2-d), cohorient = cpsd_full_orient (802-d; EdgeGAT's is the sweep network).
Mocks: `--mock --names t25m_arch_sage_none_v2_N100_s123 t25m_arch_gat_none_v2_N100_s123 --label-set v2`.

Label set: every production job trains on label_set "v2" (the Ng = 2 balcony B2/T2 relabel R1) by default;
`--label-set orig` selects the stored labels (stand-in / history runs).  --job resolves the name on the requested
--label-set and --seeds (the seed in the name is always accepted); --launch passes --label-set to every subprocess.
Mock names carry their label set before N (t25m_sweep_v2_N100_s124), as the mask names do (t25_mask_v2_...); a main / sweep / ec04 name
does NOT, so a run folder is bound to ONE label set: before training (and before --launch starts anything) the
run folder's config.json is compared with the job (label set, edge mode, shape loss, node features, seed, pool,
train / val lists, epochs) and a mismatch is refused (check_resume).  A different --epochs on an existing run is
refused unless --allow-epoch-change (a deliberate extension of a partial run, or a smoke override).

T26 (2026-12-01; d_common.t26_jobs, a separate registry): kinds t26grid (30), t26nsweep (33), t26seedsplit (8) = 71 jobs, runs in
runs/T26/<name>, launch records / train_times.csv in results/T26_ablation/train/:
    python tools/run_stage.py pipeline/d_train.py --list --kind t26grid t26nsweep t26seedsplit
    python tools/run_stage.py pipeline/d_train.py --launch t26grid t26nsweep t26seedsplit --max-parallel K --slots K
T26 and T25 kinds are launched separately.  Each T26 job's split draw is job.extra["split_draw"] (decoupled from the training seed
for t26seedsplit), recorded through fr_train Job.extra["record"] as pipeline_options split_draw / training_seed / t26_kind and
checked on resume.  Mocks (N 100, 3 epochs, runs/T26_mock): `--mock --names <d_common.t26_mock_jobs names> --label-set v2`.

T27 (2026-12-02; d_common.t27_jobs, a separate registry): the orientation redo - kinds t27main (3), t27sweep (22 new; 18 of the
40 are reused T25 / T26 runs of the identical protocol, d_common.t27_reuse_map), t27mask (3, through d_mask_train.run_job with
geom_orient edges) = 28 jobs, runs in runs/T27/<name>, launch records / train_times.csv / reuse_check.json in
results/T27_downstream_orient/train/:
    python tools/run_stage.py pipeline/d_train.py --list --kind t27main t27sweep t27mask
    python tools/run_stage.py pipeline/d_train.py --t27-reuse-check            # the reused folders against their T27 job
    python tools/run_stage.py pipeline/d_train.py --launch t27main t27sweep t27mask --max-parallel K --slots K
T27 jobs record split_draw / training_seed / t27_kind (pipeline_options).  Mocks (runs/T27_mock; t27m_sweep_v2_N100_s123 reuses
the T25 mock t25m_arch_gat_orient_v2_N100_s123): `--mock --names <d_common.t27_mock_jobs names> --label-set v2`.

WP-C hook (the launcher's --label-set and --seeds are passed through: job_specs(label_set, seeds)): if pipeline/d_mask_train.py exists and defines job_specs() -> list[d_common.JobSpec] and
run_job(spec, threads, epochs, run_root) -> int, `--launch mask` schedules its jobs (both mask arms: t25_mask_* and
t25_maskflag_*, kinds "mask") with the same scheduler.  A job's node input is spec.extra["node_feature_mode"] (default
"psd"; the maskflag arm "psd_mask") and is part of the resume check.  Memory: a mask job holds four record pools
(T17's footprint, weight 1.0); on this machine run at most two at once (--slots 2).
"""

from __future__ import annotations

import argparse
import dataclasses
import importlib
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import d_common as D  # noqa: E402

C = D.C


def _spec(name: str, label_set: str | None = None, seeds=D.SEEDS) -> D.JobSpec:
    """A --job name resolved on the label set and seeds actually requested (the seed in the name is always accepted).
    Mock names encode their label set (t25m_<kind>_v2_N..._s<seed>), so they are looked up in both mock registries."""
    label_set = label_set or D.LABEL_SET
    seeds = tuple(dict.fromkeys([*seeds, *([D.run_seed(name)] if D.run_seed(name) is not None else [])]))
    regs = [D.all_jobs(label_set, seeds), _mask_jobs(label_set, seeds), D.mock_jobs("orig"), D.mock_jobs("v2"),
            D.mock_arch_jobs("orig"), D.mock_arch_jobs("v2"),
            D.t26_jobs(label_set), D.t26_mock_jobs("orig"), D.t26_mock_jobs("v2")]          # T26 (2026-12-01)
    for reg in regs:
        if name in reg:
            return reg[name]
    if name.startswith(("t27_", "t27m_")):                                                  # T27 (2026-12-02)
        for reg in (D.t27_jobs(label_set), D.t27_mock_jobs("orig"), D.t27_mock_jobs("v2")):
            if name in reg:
                return reg[name]
    if name.startswith(("t28_", "t28m_")):
        for reg in (D.t28_jobs(label_set), D.t28_mock_jobs(label_set)):
            if name in reg:
                return reg[name]
    other = [ls for ls in ("orig", "v2") if ls != label_set and (name in D.all_jobs(ls, seeds) or name in _mask_jobs(ls, seeds)
                                                                 or name in D.t26_jobs(ls))]
    hint = f" (it exists under --label-set {other[0]})" if other else ""
    raise SystemExit(f"unknown job {name!r} for --label-set {label_set}{hint}")


def _mask_jobs(label_set: str | None = None, seeds=D.SEEDS) -> dict[str, D.JobSpec]:
    """WP-C's jobs through the hook (empty until d_mask_train.py exists), on the launcher's label set / seeds
    (d_mask_train.job_specs(label_set, seeds); label_set "all" = both, used to resolve a --job by name)."""
    if not (HERE / "d_mask_train.py").exists():
        return {}
    mod = importlib.import_module("d_mask_train")
    return {s.name: s for s in mod.job_specs(label_set or D.LABEL_SET, [x for x in seeds if x in D.SEEDS])}   # arms: 123-125 only


def check_resume(spec: D.JobSpec, run_root: Path, epochs: int | None = None, allow_epoch_change: bool = False) -> list[str]:
    """Differences between an existing run folder (config.json, train/val_split.txt) and the job; [] = none / no folder.
    Compared: label set (a config without one is "orig"), edge mode, shape loss, node features, seed, pool, record pools,
    train / val lists and epochs (epochs only unless allow_epoch_change, and not on a complete run)."""
    import json
    rd = Path(run_root) / spec.name
    cj = rd / "config.json"
    if not cj.exists():
        return []
    cfg = json.loads(cj.read_text(encoding="utf-8"))
    po = cfg.get("pipeline_options", {})
    pools = spec.extra.get("pools")
    want_pools = [str(Path(p)) for p in pools] if pools else None
    have_pools = [str(Path(p)) for p in po["record_pools"]] if po.get("record_pools") else None
    want_pool = want_pools[0] if want_pools else spec.pool
    want_loss = spec.extra.get("shape_loss", "signinv")
    have_arch = "graphsage" if "gnn_hid" in cfg else "edgegat"          # GraphSAGE's config has gnn_hid, EdgeGAT's hidden_dim
    checks = [("arch", have_arch, spec.extra.get("arch", "edgegat")),
              ("label_set", po.get("label_set", "orig"), spec.label_set),
              ("edge_feature_mode", cfg.get("edge_feature_mode"), spec.edge),
              ("shape_loss", po.get("shape_loss"), want_loss),
              ("node_feature_mode", po.get("node_feature_mode"), spec.extra.get("node_feature_mode", "psd")),
              ("seed", cfg.get("seed"), spec.seed),
              ("pool", str(Path(cfg.get("dataset_root") or cfg.get("phase1_dir", "")).resolve()),   # GraphSAGE: phase1_dir
               str(Path(want_pool).resolve())),
              ("record_pools", have_pools, want_pools)]
    if want_loss == "signinv_amp":
        checks += [("amp_lambda", po.get("amp_lambda"), float(spec.extra["amp_lambda"])),
                   ("amp_tau", po.get("amp_tau"), float(spec.extra["amp_tau"]))]
    if "split_draw" in spec.extra:                               # T26 jobs record their split draw (training seed decoupled)
        checks += [("split_draw", po.get("split_draw"), int(spec.extra["split_draw"]))]
    for key, f, lst in (("train", "train_split.txt", spec.train_list), ("val", "val_split.txt", spec.val_list)):
        if (rd / f).exists():
            checks.append((f"{key} list ({Path(lst).name})", D.read_csv_lines(rd / f), D.read_csv_lines(lst)))
    if not allow_epoch_change and not (rd / "run_summary.json").exists():
        checks.append(("epochs", cfg.get("epochs", cfg.get("n_epoch")), int(epochs or spec.epochs)))   # GraphSAGE: n_epoch
    out = []
    for k, have, want in checks:
        if have != want:
            def sh(v):
                return f"<{len(v)} names>" if isinstance(v, list) and len(v) > 4 else v
            out.append(f"{k}: run folder has {sh(have)!r}, job wants {sh(want)!r}")
    return out


def _refuse_if_mismatch(spec: D.JobSpec, run_root: Path, epochs: int | None, allow_epoch_change: bool) -> None:
    bad = check_resume(spec, run_root, epochs, allow_epoch_change)
    if bad:
        raise SystemExit(f"{spec.name}: refusing to resume / reuse {Path(run_root) / spec.name} - it was not trained as this job:\n  "
                         + "\n  ".join(bad) + "\n  (use another --run-root, or move the folder away; --allow-epoch-change only "
                         "permits a different epoch count)")


def run_job(spec: D.JobSpec, threads: int = D.THREADS, epochs: int | None = None, run_root: Path | None = None,
            allow_epoch_change: bool = False) -> int:
    """One run through fr_train.train (what k_train.run_one does, plus label_set and pools=None); EdgeGAT unless the job's
    extra["arch"] says "graphsage" (the T25 arch jobs)."""
    os.environ.setdefault("OMP_NUM_THREADS", str(threads))
    os.environ.setdefault("MKL_NUM_THREADS", str(threads))
    run_root = Path(run_root) if run_root else D.default_run_root(spec)     # T25: unchanged; t26_ / t26m_: runs/T26(_mock)
    if run_root.resolve() == C.RUNS.resolve():
        raise SystemExit("refusing to train into the paper's runs/")
    _refuse_if_mismatch(spec, run_root, epochs, allow_epoch_change)
    import fr_edge_modes
    import fr_train

    fr_edge_modes.install_t25_modes()
    if spec.kind == "mask" or spec.extra.get("pools"):          # the mask arms (and their mocks): record pools
        return importlib.import_module("d_mask_train").run_job(spec, threads, epochs, run_root)
    miss = [s for s in D.read_csv_lines(spec.train_list) + D.read_csv_lines(spec.val_list) if not (spec.pool / s).exists()]
    if miss:
        raise SystemExit(f"{spec.name}: {len(miss)} samples missing from {spec.pool}, e.g. {miss[0]}")
    fields = {f.name for f in dataclasses.fields(fr_train.Job)}
    kw = dict(name=spec.name, arch=spec.extra.get("arch", "edgegat"), n=spec.n, edge_feature_mode=spec.edge, epochs=spec.epochs, seed=spec.seed,
              note=spec.note, shape_loss=spec.extra.get("shape_loss", "signinv"),
              node_feature_mode=spec.extra.get("node_feature_mode", "psd"))
    if spec.extra.get("shape_loss") == "signinv_amp":          # the diagnostics: lambda / tau go to the trainer through Job.extra
        kw["extra"] = {"amp_lambda": float(spec.extra["amp_lambda"]), "amp_tau": float(spec.extra["amp_tau"])}
    if "t27_kind" in spec.extra:                                 # T27 (2026-12-02): its own bookkeeping keys
        kw["extra"] = {**kw.get("extra", {}), "record": t27_record(spec)}
    elif "split_draw" in spec.extra:                             # T26: recorded in config.json / run_summary.json (fr_train)
        kw["extra"] = {**kw.get("extra", {}), "record": {"split_draw": int(spec.extra["split_draw"]), "training_seed": int(spec.seed),
                                                         "t26_kind": spec.extra.get("t26_kind", spec.kind)}}
    if "label_set" in fields:
        kw["label_set"] = spec.label_set
    elif spec.label_set != "orig":
        raise SystemExit(f"{spec.name}: fr_train.Job has no label_set field yet (WP-A) - cannot train on {spec.label_set!r}")
    job = fr_train.Job(**kw)
    return fr_train.train(job, threads=threads, resume_every=25, epochs=epochs, run_root=run_root,
                          train_list=spec.train_list, val_list=spec.val_list, pool=spec.pool, pools=None)


def t27_record(spec: D.JobSpec) -> dict:
    """What a T27 run records in config.json pipeline_options / run_summary.json (fr_train Job.extra["record"])."""
    return {"split_draw": int(spec.extra["split_draw"]), "training_seed": int(spec.seed), "t27_kind": spec.extra["t27_kind"]}


def _data_tail(p) -> str:
    """A data path from 'data' on (a run trained in a worktree or on another computer names that machine's folder)."""
    parts = [x.lower() for x in Path(str(p)).parts]
    return "/".join(parts[parts.index("data"):]) if "data" in parts else "/".join(parts)


def t27_reuse_check(mock: bool = False, label_set: str = "v2") -> dict:
    """Every reused T27 sweep run checked against its T27 job from the run folder itself (config.json, run_summary.json, the
    split files, the checkpoints): model, edge mode and dim, N, epochs, training seed, split draw, pool, train / val lists,
    loss, label set, node input, record pools, hidden / layers / heads, frequency weight, threads, completeness, the three
    checkpoints.  No network is loaded."""
    import json
    specs = D._t27_mock_specs(label_set) if mock else D.t27_all_specs(label_set)
    cands = D.t27_reuse_candidates(label_set, mock)
    out = {}
    for nm, runs in cands.items():
        sp = specs[nm]
        res = {"run": runs[0], "candidates": runs, "checks": {}, "fail": []}
        out[nm] = res
        try:
            rd = D.resolve_run(nm)
        except FileNotFoundError as e:
            res["fail"].append(f"missing: {e}")
            continue
        res["run_dir"] = str(rd.relative_to(D.REPO))
        cfg = json.loads((rd / "config.json").read_text(encoding="utf-8")) if (rd / "config.json").exists() else {}
        sj = rd / "run_summary.json"
        summ = json.loads(sj.read_text(encoding="utf-8")) if sj.exists() else {}
        po = cfg.get("pipeline_options", {})
        draw = summ.get("split_draw", po.get("split_draw"))
        draw_src = "recorded" if draw is not None else "the seed's own draw (lists compared below)"
        if draw is None:
            draw = D.SPLIT_DRAW.get(int(cfg.get("seed", -1)))
        lst = lambda f: D.read_csv_lines(rd / f) if (rd / f).exists() else None   # noqa: E731
        checks = [
            ("complete (run_summary.json)", sj.exists(), True),
            ("model", "graphsage" if "gnn_hid" in cfg else "edgegat", sp.extra.get("arch", "edgegat")),
            ("summary arch", summ.get("arch"), sp.extra.get("arch", "edgegat")),
            ("edge_feature_mode", cfg.get("edge_feature_mode"), sp.edge),
            ("summary edge_feature_mode", summ.get("edge_feature_mode"), sp.edge),
            ("edge_feat_dim", cfg.get("edge_feat_dim"), 2),
            ("N (n_population)", summ.get("n_population"), sp.n),
            ("N (n_train + n_val)", (summ.get("n_train_samples") or 0) + (summ.get("n_val_samples") or 0), sp.n),
            ("epochs (config)", cfg.get("epochs"), sp.epochs),
            ("epochs (summary)", summ.get("epochs"), sp.epochs),
            ("training seed (config)", cfg.get("seed"), sp.seed),
            ("training seed (summary)", summ.get("seed"), sp.seed),
            ("split draw", draw, sp.extra["split_draw"]),
            ("pool (dataset_root)", _data_tail(cfg.get("dataset_root", "")), _data_tail(sp.pool)),
            ("train manifest", _data_tail(summ.get("train_manifest", "")), _data_tail(sp.train_list)),
            ("val manifest", _data_tail(summ.get("val_manifest", "")), _data_tail(sp.val_list)),
            ("train_split.txt == job train list", lst("train_split.txt"), D.read_csv_lines(sp.train_list)),
            ("val_split.txt == job val list", lst("val_split.txt"), D.read_csv_lines(sp.val_list)),
            ("label_set", po.get("label_set"), sp.label_set),
            ("shape_loss", po.get("shape_loss"), sp.extra.get("shape_loss", "signinv")),
            ("node_feature_mode", po.get("node_feature_mode"), sp.extra.get("node_feature_mode", "psd")),
            ("record_pools", po.get("record_pools"), None),
            ("node_feat_dim", cfg.get("node_feat_dim"), 400),
            ("hidden_dim / num_layers / num_heads", [cfg.get("hidden_dim"), cfg.get("num_layers"), cfg.get("num_heads")], [32, 3, 4]),
            ("freq_loss_weight", cfg.get("freq_loss_weight"), 0.25),
            ("threads", summ.get("threads"), D.THREADS),
            ("checkpoint rule best_model = best total validation loss",
             str(summ.get("checkpoint_rule", "")).startswith("best_model.pt = lowest validation total loss"), True),
            ("checkpoints best_model / best_shape_model / last_model",
             [(rd / "checkpoints" / f"{c}.pt").exists() for c in D.CKPTS], [True, True, True]),
        ]
        for k, have, want in checks:
            ok = have == want
            res["checks"][k] = "ok" if ok else {"run": have if not isinstance(have, list) or len(have) <= 4 else f"<{len(have)} names>",
                                                "job": want if not isinstance(want, list) or len(want) <= 4 else f"<{len(want)} names>"}
            if not ok:
                res["fail"].append(k)
        res["split_draw_source"] = draw_src
        res["best_epoch"], res["train_time_s"] = summ.get("best_epoch"), summ.get("train_time_s")
        if len(runs) > 1:
            res["note"] = f"{len(runs)} registered runs have this protocol; the first is used"
    return {"mock": mock, "label_set": label_set, "n_reused": len(out), "pass": all(not r["fail"] for r in out.values()),
            "runs": out}


def status(spec: D.JobSpec, root: Path) -> str:
    rd = root / spec.name
    if (rd / "run_summary.json").exists():
        return "done"
    if (rd / "checkpoints" / "resume.pt").exists():
        return "partial"
    return "todo"


def schedule(specs: list[D.JobSpec], max_parallel: int, slots: float, epochs: int | None, run_root: Path,
             log_dir: Path, allow_epoch_change: bool = False) -> dict:
    """Run the jobs as subprocesses, heaviest first, within the process and memory-slot budgets."""
    log_dir.mkdir(parents=True, exist_ok=True)
    bad = {s.name: check_resume(s, run_root, epochs, allow_epoch_change) for s in specs}
    bad = {k: v for k, v in bad.items() if v}
    if bad:                                   # also catches a complete run of another label set that would be skipped
        raise SystemExit("refusing to launch - run folders not trained as these jobs:\n" + "\n".join(
            f"  {k}: " + "; ".join(v) for k, v in bad.items()))
    env = {**os.environ, "OMP_NUM_THREADS": str(D.THREADS), "MKL_NUM_THREADS": str(D.THREADS),
           "OPENBLAS_NUM_THREADS": str(D.THREADS), "PYTHONIOENCODING": "utf-8"}
    todo = sorted([s for s in specs if status(s, run_root) != "done"], key=lambda s: (-(s.n * s.epochs), s.name))
    done_already = [s.name for s in specs if status(s, run_root) == "done"]
    for n in done_already:
        D.log(f"[skip] {n}: complete")
    running: dict[str, tuple] = {}
    results: dict[str, dict] = {}
    used = 0.0
    while todo or running:
        i = 0
        while i < len(todo) and len(running) < max_parallel:
            s = todo[i]
            if used + s.weight <= slots + 1e-9 or not running:        # a job heavier than the budget runs alone
                cmd = [sys.executable, "-u", str(Path(__file__).resolve()), "--job", s.name, "--threads", str(D.THREADS),
                       "--run-root", str(run_root), "--label-set", s.label_set, "--seeds", str(s.seed)]
                if epochs:
                    cmd += ["--epochs", str(epochs)]
                if allow_epoch_change:
                    cmd += ["--allow-epoch-change"]
                fh = (log_dir / f"{'T28' if s.name.startswith('t28') else 'T27' if s.name.startswith('t27') else 'T26' if s.name.startswith('t26') else 'T25'}_train_{s.name}.log").open("a", encoding="utf-8")
                p = subprocess.Popen(cmd, cwd=str(C.REPO), env=env, stdout=fh, stderr=subprocess.STDOUT)
                running[s.name] = (p, fh, time.time(), s)
                used += s.weight
                D.log(f"[launch] {s.name} pid {p.pid} (slots {used:.2f}/{slots}, {len(running)} running)")
                todo.pop(i)
            else:
                i += 1
        time.sleep(2.0)
        for n, (p, fh, t0, s) in list(running.items()):
            rc = p.poll()
            if rc is not None:
                fh.close()
                used -= s.weight
                results[n] = {"rc": rc, "wall_s": round(time.time() - t0, 1)}
                running.pop(n)
                D.log(f"[exit] {n}: rc {rc}, {D.fmt_s(results[n]['wall_s'])}")
    return results


def collect(run_root: Path, out: Path) -> list[dict]:
    """train_times.csv: per run, N, epochs, train time (run_summary.json), epoch-time median (epoch_times.csv if any)."""
    import statistics
    rows = []
    for rd in sorted(run_root.glob("t2[5678]*")):             # T28 uses its own run root too
        sj = rd / "run_summary.json"
        if not sj.exists():
            continue
        import json
        s = json.loads(sj.read_text(encoding="utf-8"))
        r = {"run": rd.name, "n_population": s["n_population"], "edge": s["edge_feature_mode"], "epochs": s["epochs"],
             "seed": s["seed"], "best_epoch": s["best_epoch"], "best_val_loss": s["best_val_loss"],
             "train_time_s": s["train_time_s"], "threads": s["threads"], "label_set": s.get("label_set", "orig")}
        et = D.read_csv(rd / "epoch_times.csv")
        if et:
            v = [float(x["epoch_time_s"]) for x in et]
            r["epoch_time_median_s"], r["epoch_time_mean_s"] = statistics.median(v), sum(v) / len(v)
        else:
            r["epoch_time_mean_s"] = s["train_time_s"] / max(1, s["epochs"])
        rows.append(r)
    if rows:
        D.write_csv(out / "train_times.csv", rows)
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--list", action="store_true")
    g.add_argument("--launch", nargs="+", choices=["main", "sweep", "ec04", "mask", "diag", "arch", *D.T26_KINDS, *D.T27_KINDS, *D.T28_KINDS])
    g.add_argument("--job")
    g.add_argument("--collect", action="store_true")
    g.add_argument("--t27-reuse-check", nargs="?", const="real", choices=["real", "mock"], default=None,
                   help="T27: check every reused sweep run against its T27 job (run folder only; `mock`: the mock reuse) -> "
                        "results/T27_downstream_orient[/_mock]/train/reuse_check.json")
    g.add_argument("--mock", action="store_true", help="N 100, 3 epochs, one seed, one job per type (runs/T25_mock); "
                                                       "--names also selects the t25m_arch_* mocks")
    ap.add_argument("--max-parallel", type=int, default=6)
    ap.add_argument("--slots", type=float, default=3.0, help="memory budget in N = 2000-network units (rule 5: 3)")
    ap.add_argument("--seeds", type=int, nargs="+", default=list(D.SEEDS) + list(D.EXTRA_SEEDS),
                    help="training seeds to register (default 123-130: 126-130 only exist as small-N sweep seeds)")
    ap.add_argument("--names", nargs="+", default=None, help="only these job names")
    ap.add_argument("--kind", nargs="+", default=None)
    ap.add_argument("--label-set", default="v2", choices=["orig", "v2"],
                    help="labels the networks train on (default v2 = the Ng = 2 balcony relabel R1; orig = stored labels)")
    ap.add_argument("--allow-epoch-change", action="store_true",
                    help="resume a run whose stored epoch count differs from --epochs / the job (deliberate extension)")
    ap.add_argument("--threads", type=int, default=D.THREADS)
    ap.add_argument("--epochs", type=int, default=None, help="override (mock / smoke only)")
    ap.add_argument("--run-root", type=Path, default=None)
    a = ap.parse_args()
    if a.mock or (a.job and a.job.startswith(("t25m_", "t26m_", "t27m_", "t28m_"))):
        D.set_mock(True)
    D.LABEL_SET = a.label_set          # d_mask_train reads it
    root = a.run_root or D.runs_root()
    t26 = bool(a.launch) and set(a.launch) <= set(D.T26_KINDS)            # T26 (2026-12-01): own run root and results folder
    if a.launch and not t26 and set(a.launch) & set(D.T26_KINDS) and not a.run_root:
        raise SystemExit("launch T26 kinds and T25 kinds separately (their runs live in runs/T26 and runs/T25)")
    if t26 and not a.run_root:
        root = D.T26_RUNS
    t27 = bool(a.launch) and set(a.launch) <= set(D.T27_KINDS)            # T27 (2026-12-02): own run root and results folder
    if a.launch and not t27 and set(a.launch) & set(D.T27_KINDS) and not a.run_root:
        raise SystemExit("launch T27 kinds separately (their runs live in runs/T27)")
    if t27 and not a.run_root:
        root = D.T27_RUNS
    t28 = bool(a.launch) and set(a.launch) <= set(D.T28_KINDS)
    if t28 and not a.run_root:
        root = D.T28_RUNS
    if a.t27_reuse_check:
        D.set_mock(a.t27_reuse_check == "mock")
        res = t27_reuse_check(a.t27_reuse_check == "mock", a.label_set)
        D.write_json(D.t27_out_dir("train") / "reuse_check.json", res)
        for nm, r in res["runs"].items():
            D.log(f"{nm:<26} -> {r['run']:<36} {'ok' if not r['fail'] else 'FAIL: ' + '; '.join(r['fail'])}")
        D.log(f"reused {res['n_reused']}, pass {res['pass']}")
        return 0 if res["pass"] else 1

    if a.job:
        if a.job.startswith(("t26_", "t26m_", "t27_", "t27m_", "t28_", "t28m_")) and not a.run_root:
            root = D.default_run_root(a.job)
        return run_job(_spec(a.job, a.label_set, a.seeds), a.threads, a.epochs, root, a.allow_epoch_change)
    if a.collect:
        t26root = Path(root).resolve() == D.T26_RUNS.resolve()         # T26 runs: results/T26_ablation/train
        t27root = Path(root).resolve() in (D.T27_RUNS.resolve(), D.T27_MOCK_RUNS.resolve())   # T27: results/T27_downstream_orient/train
        t28root = Path(root).resolve() in (D.T28_RUNS.resolve(), D.T28_MOCK_RUNS.resolve())
        rows = collect(root, D.t28_out_dir("train") if t28root else D.t27_out_dir("train") if t27root else D.t26_out_dir("train") if t26root else D.out_dir("train"))
        for r in rows:
            D.log(f"{r['run']:<34} N {r['n_population']:>5} ep {r['epochs']:>5} {D.fmt_s(r['train_time_s']):>9} "
                  f"best epoch {r['best_epoch']}")
        return 0
    if a.list:
        reg = {**D.all_jobs(a.label_set, a.seeds), **_mask_jobs(a.label_set, a.seeds),
               **{n: s for n, s in D.t26_jobs(a.label_set).items() if s.seed in a.seeds}}
        if a.kind and set(a.kind) & set(D.T27_KINDS):                    # T27: listed only on request (--kind t27...)
            reg.update({n: s for n, s in D.t27_jobs(a.label_set).items() if s.seed in a.seeds})
        if a.kind and set(a.kind) & set(D.T28_KINDS):
            reg.update({n: s for n, s in D.t28_jobs(a.label_set).items() if s.seed in a.seeds})
        tot, cnt = 0.0, 0
        for nm, s in reg.items():
            if a.kind and s.kind not in a.kind:
                continue
            r = a.run_root or (D.default_run_root(s) if nm.startswith(("t26", "t27")) else root)
            D.log(f"{s.kind:<6} {nm:<34} N {s.n:>5} ep {s.epochs:>5} edge {s.edge:<17} labels {s.label_set:<4} w {s.weight:.2f} {status(s, r)}"
                  + (f"  [{s.extra['arch']}]" if "arch" in s.extra else "")
                  + (f"  draw {s.extra['split_draw']}" if "split_draw" in s.extra else ""))
            tot += s.n * s.epochs
            cnt += 1
        D.log(f"jobs {cnt}, graph-epochs total {tot:.3g}")
        if a.kind and "t27sweep" in a.kind:
            for nm, run in D.t27_reuse_map(a.label_set).items():
                D.log(f"reused {nm:<26} = {run}")
        return 0
    if a.mock:
        reg = {**D.mock_jobs(a.label_set), **D.mock_arch_jobs(a.label_set), **D.t26_mock_jobs(a.label_set)}
        if a.names and any(n.startswith("t27m_") for n in a.names):     # T27 mocks (2026-12-02): only when named
            reg.update(D.t27_mock_jobs(a.label_set))
        if a.names and any(n.startswith("t28m_") for n in a.names):
            reg.update(D.t28_mock_jobs(a.label_set))
        specs = [s for n, s in reg.items() if (n in a.names if a.names else n in D.mock_jobs(a.label_set))]   # default: unchanged
        t26m = [s.name.startswith("t26m_") for s in specs]
        if any(t26m) and not all(t26m):
            raise SystemExit("mock T26 (t26m_*) and T25 mocks separately")
        t27m = [s.name.startswith("t27m_") for s in specs]
        if any(t27m) and not all(t27m):
            raise SystemExit("mock T27 (t27m_*) separately")
        mroot, mout = (D.T26_MOCK_RUNS, D.t26_out_dir("train")) if any(t26m) else (D.T25_MOCK_RUNS, D.out_dir("train"))
        if any(t27m):
            mroot, mout = D.T27_MOCK_RUNS, D.t27_out_dir("train")
        if any(s.name.startswith("t28m_") for s in specs):
            mroot, mout = D.T28_MOCK_RUNS, D.t28_out_dir("train")
        res = schedule(specs, min(a.max_parallel, 4), a.slots, a.epochs, mroot, D.LOGS, a.allow_epoch_change)
        D.write_json(mout / "mock_launch.json", res)
        collect(mroot, mout)
        return 0 if all(v["rc"] == 0 for v in res.values()) else 1

    reg = {**D.all_jobs(a.label_set, a.seeds), **_mask_jobs(a.label_set, a.seeds),
           **{n: s for n, s in D.t26_jobs(a.label_set).items() if s.seed in a.seeds}}
    if t27:
        reg = {n: s for n, s in D.t27_jobs(a.label_set).items() if s.seed in a.seeds}
    if t28:
        reg = {n: s for n, s in D.t28_jobs(a.label_set).items() if s.seed in a.seeds}
    specs = [s for s in reg.values() if s.kind in a.launch and (not a.names or s.name in a.names)]
    if "mask" in a.launch and not any(s.kind == "mask" for s in specs):
        D.log("[note] no mask jobs: pipeline/d_mask_train.py (WP-C) is not there or defines none")
    miss = sorted({str(s.pool) for s in specs if not s.pool.exists()} | {str(p) for s in specs for p in (s.train_list, s.val_list)
                                                                        if not p.exists()})
    if miss:
        raise SystemExit(f"missing inputs: {miss}")
    if t27 and "t27sweep" in a.launch:                                  # the reused runs are not trained; say if any is not here
        chk = t27_reuse_check(False, a.label_set)
        D.write_json(D.t27_out_dir("train") / "reuse_check.json", chk)
        bad = {k: v["fail"] for k, v in chk["runs"].items() if v["fail"]}
        if bad:
            D.log(f"[warn] {len(bad)} reused T27 sweep runs do not check out here (absent on this computer, or a mismatch): "
                  + "; ".join(f"{k}: {v[0]}" for k, v in list(bad.items())[:5]))
    res = schedule(specs, a.max_parallel, a.slots, a.epochs, root, D.LOGS, a.allow_epoch_change)
    out = D.t28_out_dir("train") if t28 else D.t27_out_dir("train") if t27 else D.t26_out_dir("train") if t26 else D.out_dir("train")
    path = out / "train_launch.json"
    import json
    old = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    old.update(res)
    D.write_json(path, old)
    collect(root, out)
    return 0 if all(v["rc"] == 0 for v in res.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
