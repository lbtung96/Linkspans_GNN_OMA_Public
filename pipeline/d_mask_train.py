"""T25 mask arms (EC-30 / EC-41) - the training job definitions, for d_train.py's WP-C hook.  Defines; trains nothing itself.

    python tools/run_stage.py pipeline/d_train.py --list --kind mask
    python tools/run_stage.py pipeline/d_train.py --launch mask --slots 2        # after d_mask_prepare --part data/load pass

Two arms, each three seeds, both on the same data (data/T25_mask, four sparse sensor layouts per structure):

  mask      t25_mask_<ls>_N2000_s<seed>      node input "psd" (400-d), exactly the dense network's input format
  maskflag  t25_maskflag_<ls>_N2000_s<seed>  node input "psd_mask" (401-d): PSD + a 0/1 column, 1 = measured sensor,
                                             0 = node filled by propagation (from the sample's mask_sensor_nodes)

Each is the sweep's N = 2000 job (EdgeGAT, cpsd_full_orient, sign-invariant loss, N 2000, SWEEP_EPOCHS = 1000 epochs,
2 torch threads, the seed's split draw d_common.splits_for_seed(seed): 123 -> data/splits_v2, 124 -> draw1, 125 -> draw2)
with ONE change (two for maskflag): the inputs are the four sensor-layout pools of data/T25_mask (records.py draws one
layout per structure per epoch, EPOCH_SEED 20261130).  Validation: fr_train builds the validation set once from
pools[0] (only the training set is a records.VariantSet), so each validation structure is scored on its pool-0 masked
layout, the same in every epoch.  The record is the dense network's (base 20261125), the labels are the T13 labels
(byte-identical, checked by d_mask_prepare) under the run's label set, so the mask-trained and the dense-trained
(t25_sweep_N2000_s<seed>, same seed, same draw) networks differ only by the masking.  Every U_2000 structure is in every
pool, whatever its role, so the data serve all three draws.

Names carry the label set (t25_mask_v2_..., "orig": t25_mask_N2000_s<seed>), so a subprocess launched by name
(d_train --job) finds the label set again.  Memory: four pools at N 2000 = T17's footprint (~7 GB resident, 9.4 GB
committed per run): weight 1.0; on this machine (about 17 GB free) at most two at once.

Real jobs require results/T25_downstream/mask_arm/full_gates.json and full_load_check.json to pass; the mocks
(mock_specs: the pilot's 20 structures, data/T25_mask_pilot) require the pilot's.
"""

from __future__ import annotations

import dataclasses
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import d_common as D  # noqa: E402
import d_mask_common as M  # noqa: E402

LABEL_SETS = ("orig", "v2")
ARMS = {"mask": "psd", "maskflag": "psd_mask"}          # arm -> node feature mode
ARM_NOTE = {"mask": "4 sparse sensor-layout pools (masked + propagated inputs), node PSD (400-d)",
            "maskflag": "4 sparse sensor-layout pools (masked + propagated inputs), node PSD + measured flag (401-d)"}


def mask_name(seed: int, label_set: str = "orig", arm: str = "mask") -> str:
    tag = "" if label_set == "orig" else f"{label_set}_"
    return f"t25_{arm}_{tag}N{D.MAIN_N}_s{seed}"


def job_specs(label_set: str | None = None, seeds=D.SEEDS) -> list[D.JobSpec]:
    """Both arms' jobs for one label set (default d_common.LABEL_SET; "all" = both label sets)."""
    pools = [str(p) for p in M.pool_dirs(M.DATA_ROOT)]
    label_set = label_set or getattr(D, "LABEL_SET", "orig")
    out = []
    for ls in (LABEL_SETS if label_set == "all" else (label_set,)):
        for arm, mode in ARMS.items():
            for s in seeds:
                sp = D.splits_for_seed(s)
                tr, va = sp / f"N{D.MAIN_N}_train.txt", sp / f"N{D.MAIN_N}_val.txt"
                out.append(D.JobSpec(mask_name(s, ls, arm), "mask", D.MAIN_N, s, D.SWEEP_EPOCHS, D.EDGE_FULL, Path(pools[0]),
                                     tr, va, ls, f"T25 {arm} arm (EC-30/41): the sweep's N2000 job (split draw "
                                                 f"{D.SPLIT_DRAW[s]}) on {ARM_NOTE[arm]}, one own record per structure",
                                     extra={"pools": pools, "node_feature_mode": mode, "arm": arm}))
    return out


def mock_lists(label_set: str) -> tuple[Path, Path]:
    """Train / val lists of the mask pilot's structures (mock only): one validation structure per Ng (its last)."""
    names = sorted(p.name for p in M.pool_dir(M.PILOT_ROOT, 0).glob("*.npz"))
    if not names:
        raise FileNotFoundError(f"no mask pilot in {M.PILOT_ROOT}")
    va = [[n for n in names if f"_Ng{g}_" in n][-1] for g in D.C.NG_VALUES]
    tr = [n for n in names if n not in va]
    d = D.T25_MOCK_RUNS / "_lists"
    d.mkdir(parents=True, exist_ok=True)
    out = d / "mask_pilot_train.txt", d / "mask_pilot_val.txt"
    for p, lst in zip(out, (tr, va)):
        p.write_text("".join(x + "\n" for x in lst), encoding="utf-8")
    return out


def mock_specs(label_set: str = "orig") -> list[D.JobSpec]:
    """One mock job per arm on the pilot (data/T25_mask_pilot, 3 epochs); [] while there is no pilot."""
    if not M.pool_dir(M.PILOT_ROOT, 0).is_dir():
        return []
    tr, va = mock_lists(label_set)
    pools = [str(p) for p in M.pool_dirs(M.PILOT_ROOT)]
    tag = "" if label_set == "orig" else f"_{label_set}"
    n = len(D.read_csv_lines(tr)) + len(D.read_csv_lines(va))
    return [D.JobSpec(f"t25m_{arm}{tag}_N{n}_s123", "mock", n, 123, 3, D.EDGE_FULL, Path(pools[0]), tr, va, label_set,
                      f"T25 mock of the {arm} arm (mask pilot)", extra={"pools": pools, "node_feature_mode": mode, "arm": arm})
            for arm, mode in ARMS.items()]


def _gates_ok(mock: bool, results: Path | None = None) -> list[str]:
    tag = "pilot" if mock else "full"
    bad = []
    for f in (f"{tag}_gates.json", f"{tag}_load_check.json"):
        p = (results or M.RESULTS) / f
        if not p.exists() or not json.loads(p.read_text(encoding="utf-8")).get("pass"):
            bad.append(str(p))
    return bad


def run_job(spec: D.JobSpec, threads: int = D.THREADS, epochs: int | None = None, run_root: Path | None = None) -> int:
    import fr_train

    bad = _gates_ok(spec.kind == "mock", M.T28_RESULTS if "t28_kind" in spec.extra else None)
    if bad:
        raise SystemExit(f"{spec.name}: {bad} missing or failed - run d_mask_prepare --part data and --part load first")
    pools = [Path(p) for p in spec.extra["pools"]]
    names_tr, names_va = D.read_csv_lines(spec.train_list), D.read_csv_lines(spec.val_list)
    miss = [p / n for p in pools for n in names_tr if not (p / n).exists()]
    miss += [pools[0] / n for n in names_va if not (pools[0] / n).exists()]
    if miss:
        raise SystemExit(f"{spec.name}: {len(miss)} samples missing, e.g. {miss[0]}")
    fields = {f.name for f in dataclasses.fields(fr_train.Job)}
    kw = dict(name=spec.name, arch="edgegat", n=spec.n, edge_feature_mode=spec.edge, epochs=spec.epochs, seed=spec.seed,
              note=spec.note, shape_loss="signinv", node_feature_mode=spec.extra.get("node_feature_mode", "psd"))
    if "label_set" in fields:
        kw["label_set"] = spec.label_set
    elif spec.label_set != "orig":
        raise SystemExit(f"{spec.name}: fr_train.Job has no label_set field yet (WP-A)")
    if "t27_kind" in spec.extra:              # T27 mask arm (2026-12-02): split draw / training seed / kind recorded; T25 arms: no record
        kw["extra"] = {"record": {"split_draw": int(spec.extra["split_draw"]), "training_seed": int(spec.seed),
                                  "t27_kind": spec.extra["t27_kind"]}}
    if "t28_kind" in spec.extra:
        kw["extra"] = {"record": {"split_draw": int(spec.extra["split_draw"]), "training_seed": int(spec.seed),
                                  "t28_kind": spec.extra["t28_kind"]}}
    job = fr_train.Job(**kw)
    return fr_train.train(job, threads=threads, resume_every=25, epochs=epochs, run_root=run_root,
                          train_list=spec.train_list, val_list=spec.val_list, pool=pools[0], pools=pools)
