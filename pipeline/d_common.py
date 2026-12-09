"""T25 downstream re-run (WP-D) - shared paths, job registry, test-set registry, statistics.

Every d_*.py stage imports this.  Run from the repository root through tools/run_stage.py.

The decided protocol (2026-11-26): own excitation record per structure, ONE record per training structure
(60 s white uncorrelated support excitation, fr_train.train(pools=None)), sign-invariant shape loss + 0.25 x
frequency MSE, EdgeGATConv (hidden 32, 3 layers, 4 heads), edges cpsd_full_orient (802-d) unless an EC-04 arm
says otherwise, seeds 123-125, relabelled labels (label_set "v2" is the default of every new run; "orig" = the stored labels).

  kind      names                                        N         epochs  seeds    splits (train / val lists)
  main      t25_main_N2000_s<seed>                        2000      5000    123-125  draw 0 for every seed
  sweep     t25_sweep_N<N>_s<seed>                        100..5000 1000    123-125  per-seed draw (EC-27 option b)
  ec04      t25_ec04_<arm>_N600_s<seed>, arm in           600       1000    123-125  per-seed draw (as the sweep's N600)
            real_orient (402-d), mag_orient (402-d), orient (2-d); the 'full' arm (802-d) IS t25_sweep_N600
  mask      t25_mask_v2_N2000_s<seed>      (d_mask_*.py)  2000      1000    123-125  per-seed draw (as the sweep's N2000)
  maskflag  t25_maskflag_v2_N2000_s<seed>  (d_mask_*.py)  2000      1000    123-125  per-seed draw; node input psd_mask (401-d)
  (the mask arms are scheduled through the hook in d_train.py)
  arch      t25_arch_<model>_<edge>_N2000_s<seed>  (added 2026-11-30: the paper's "GNN model x edge input" comparison)
            2000      1000    123-125  per-seed draw, pool and protocol of t25_sweep_N2000_s<seed> (so the 3 x 2 grid's sixth cell,
            EdgeGATConv x coherency + orientation, IS t25_sweep_N2000_s<seed>, reused).  model gat (EdgeGATConv) | sage (GraphSAGE,
            GraphSAGE_Modal_GNN.ModalGNN: one scalar weight per edge from an edge MLP); edge none (mode "zero": a constant 2-d zero
            edge vector, i.e. no edge information) | orient (geom_orient, 2-d) | cohorient (cpsd_full_orient, 802-d).  Five jobs
            per seed: gat_none, gat_orient, sage_none, sage_orient, sage_cohorient.  The job's model is spec.extra["arch"].

Added 2026-11-27 (the small-N torsion-collapse follow-up; every name above is unchanged):
  sweep     t25_sweep_N<N>_s<seed>, N 100/200/400/600/800/1000, seeds 126-130 (EXTRA_SEEDS; draws 3-7), 1000 epochs: 30 jobs
  ec04      t25_ec04_<arm>_N1000_s<seed>, the three arms x seeds 123-125 at N = 1000 (the full arm is t25_sweep_N1000): 9 jobs
  diag      t25_diag_amp_<name>  kind "diag": a collapsed run's job (DIAG_SOURCES: the 3 EC-04 mag_orient N600 runs and the 5
            partly collapsed sweep runs) re-run with ONLY the shape loss changed to "signinv_amp" (sign-invariant loss + a
            one-sided hinge on the predicted / target norm ratio, GraphSAGE_Modal_GNN.amp_penalty; lambda DIAG_AMP_LAMBDA, tau
            DIAG_AMP_TAU, recorded in spec.extra and the run's config.json): 8 jobs

Added 2026-12-01 (every sweep N gets seeds 123-127; names above unchanged):
  sweep     t25_sweep_N<N>_s<seed>, N 2000/5000, seeds 126-127 (EXTRA_SEEDS_BIG_N; draws 3-4), 1000 epochs: 4 jobs

Added 2026-12-01 (T26, a separate registry t26_jobs(); every name above unchanged): kinds t26grid (30), t26nsweep (33),
t26seedsplit (8), runs in runs/T26 - see the T26 section below.

Added 2026-12-02 (T27, a separate registry t27_jobs(); every name above unchanged): the orientation redo - kinds t27main (3),
t27sweep (40, of which 18 reuse T25 / T26 runs of the identical protocol), t27mask (3), runs in runs/T27 - see the T27 section.

Split draws (EC-27 option b, d_splits.py --draws): draw 0 = data/splits_v2 (unchanged), draws 1-7 =
data/splits_v2/draw1 ... draw7.  Seed 123 -> draw 0, 124 -> draw 1, ... 130 -> draw 7 (SPLIT_DRAW).  Within each Ng a draw's
order is a permutation of the U_2000 members followed by a permutation of the other pool members
(SeedSequence([20261321, draw, Ng])); U_N = the first N/4 per Ng; roles by draw 0's rounding rule along that order.  So
U_N (N < 2000) varies between draws; U_2000 and U_5000 are the same sets in every draw.  Sweep and EC-04 jobs read every
N from data/T25_pool5000 (it holds every pool structure's one record; its U_2000 files are T13's, hard-linked; fr_train
reads only the listed names); the main network reads data/T13/trainval_N2000 as before (the same files).

Where things live: runs/T25/<name> (mock: runs/T25_mock/<name>), results/T25_downstream/<analysis>/
(mock: results/T25_downstream/_mock/<analysis>/).  Test sets are a PARAMETER of every scoring stage; the sealed
T24 sets are never read unless named on the command line.

Node input.  A network's node mode ("psd" 400-d, "psd_mask" 401-d = PSD + measured flag) is read from its run folder
(config.json pipeline_options.node_feature_mode, cross-checked with the checkpoint's node_feat_dim): node_mode().  Every
evaluation path builds the flag from what was measured in that case (load_dataset for stored samples, node_input for
in-memory inputs).  Labels: under v2 a structure without v2 labels is left out and counted (label_filter); no current
T25 test set holds one (the only one is T5 fresh_test sample_0117, which no T25 stage reads).
"""

from __future__ import annotations

import csv
import dataclasses
import json
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import fr_common as C  # noqa: E402  (puts REPO and pipeline/ on sys.path)

REPO = C.REPO
MODES = tuple(C.MODE_NAMES)
DATA = REPO / "data"
T25_RUNS = REPO / "runs" / "T25"
T25_MOCK_RUNS = REPO / "runs" / "T25_mock"
T25_RESULTS = REPO / "results" / "T25_downstream"
T25_MOCK_RESULTS = T25_RESULTS / "_mock"
EC_RUNS = REPO / "runs" / "ec"
LOGS = REPO / "logs"

SPLITS_V2 = DATA / "splits_v2"           # WP-B: nested sweep splits, fixed roles, same file names as data/splits (draw 0)
SPLIT_DRAW_BASE = 20261321               # seed registry: a draw's order within each Ng, SeedSequence([base, draw, Ng])
SPLIT_DRAW = {123: 0, 124: 1, 125: 2,    # training seed -> split draw (sweep, EC-04, mask arms); main: always draw 0
              126: 3, 127: 4, 128: 5, 129: 6, 130: 7}      # 126-130: the extra small-N sweep seeds (2026-11-27)
SPLITS_V1 = DATA / "splits"
TEST_LIST = SPLITS_V1 / "test.txt"       # the 500 paper test structures (identical in splits_v2)
POOL2000 = DATA / "T13" / "trainval_N2000" / "samples"   # own record, base 20261125, N <= 2000 train + val
POOL5000 = DATA / "T25_pool5000" / "samples"             # WP-B: one own record for the 5000 pool structures

SEEDS = (123, 124, 125)
EXTRA_SEEDS = (126, 127, 128, 129, 130)      # extra sweep seeds, N <= 1000 only (each on its own split draw 3-7)
EXTRA_SWEEP_N = (100, 200, 400, 600, 800, 1000)
# 2026-12-01: N = 2000 / 5000 also get seeds 126-127 (draws 3-4), so that every sweep N has seeds 123-127.  Not added to
# EXTRA_SWEEP_N (that tuple stays the small-N set used by the extra-seed loop and its readers).
EXTRA_SEEDS_BIG_N = (126, 127)
EXTRA_BIG_N = (2000, 5000)
EC04_EXTRA_N = (1000,)                       # EC-04 arms are also trained at N = 1000 (same pool, per-seed draw, 1000 epochs)
LABEL_SET = "v2"        # default label set of every new T25 run (R1 relabel); the launcher sets it (d_train --label-set)
SWEEP_N = (100, 200, 400, 600, 800, 1000, 2000, 5000)
MAIN_N, MAIN_EPOCHS, SWEEP_EPOCHS = 2000, 5000, 1000
EC04_N = 600
EDGE_FULL = "cpsd_full_orient"
CKPTS = ("best_model", "best_shape_model", "last_model")
BOOT_N, BOOT_SEED = 2000, 20261226
THREADS = 2


# ------------------------------------------------------------------------------------------ mock switch
_MOCK = False


def set_mock(flag: bool) -> None:
    global _MOCK
    _MOCK = bool(flag)


def is_mock() -> bool:
    return _MOCK


def runs_root() -> Path:
    return T25_MOCK_RUNS if _MOCK else T25_RUNS


def results_root() -> Path:
    return T25_MOCK_RESULTS if _MOCK else T25_RESULTS


def out_dir(analysis: str) -> Path:
    p = results_root() / analysis
    p.mkdir(parents=True, exist_ok=True)
    return p


# ------------------------------------------------------------------------------------------ job registry
@dataclass(frozen=True)
class JobSpec:
    name: str
    kind: str                    # main | sweep | ec04 | mask | mock | diag | arch | t26grid | t26nsweep | t26seedsplit
    n: int
    seed: int
    epochs: int
    edge: str
    pool: Path
    train_list: Path
    val_list: Path
    label_set: str = "orig"
    note: str = ""
    extra: dict = field(default_factory=dict, compare=False, hash=False)

    @property
    def weight(self) -> float:
        """Memory budget units (hard rule 5: at most 3 N = 2000 networks at once; 1 unit ~ one N = 2000 net)."""
        return max(0.25, self.n / 2000.0) if self.n >= 1000 else 0.25


def draw_dir(draw: int) -> Path:
    """The folder of split draw `draw`: data/splits_v2 itself for draw 0, data/splits_v2/draw<k> otherwise."""
    return SPLITS_V2 if int(draw) == 0 else SPLITS_V2 / f"draw{int(draw)}"


def splits_for_seed(seed: int) -> Path:
    """The split draw a sweep / EC-04 / mask job of this training seed uses (SPLIT_DRAW)."""
    if int(seed) not in SPLIT_DRAW:
        raise KeyError(f"seed {seed} has no split draw (SPLIT_DRAW: {SPLIT_DRAW})")
    return draw_dir(SPLIT_DRAW[int(seed)])


def _lists(n: int, splits: Path) -> tuple[Path, Path]:
    return splits / f"N{n}_train.txt", splits / f"N{n}_val.txt"


def main_name(seed: int) -> str:
    return f"t25_main_N{MAIN_N}_s{seed}"


def sweep_name(n: int, seed: int) -> str:
    return f"t25_sweep_N{n}_s{seed}"


EC04_ARMS = {"real_orient": "cpsd_real_orient", "mag_orient": "cpsd_mag_orient", "orient": "geom_orient"}
EC04_LABEL = {"full": "complex coherency + orientation (802-d)", "real_orient": "real part + orientation (402-d)",
              "mag_orient": "magnitude + orientation (402-d)", "orient": "orientation only (2-d)"}


def ec04_name(arm: str, seed: int, n: int = EC04_N) -> str:
    return f"t25_ec04_{arm}_N{n}_s{seed}"


def ec04_run_of(arm: str, seed: int, n: int = EC04_N) -> str:
    """The run name of an EC-04 arm; the full-coherency arm is the sweep's N network (reused, not retrained)."""
    return sweep_name(n, seed) if arm == "full" else ec04_name(arm, seed, n)


# The zero-amplitude diagnostic (2026-11-27): the runs whose torsion modes collapsed towards zero amplitude under the
# sign-invariant loss (predicted / target norm ratio 0.04-0.08 in the three EC-04 mag_orient N600 runs, 0.44-0.74 in the five
# sweep runs).  lambda / tau equal GraphSAGE_Modal_GNN.AMP_LAMBDA / AMP_TAU (the trainer takes them from the job's extra).
DIAG_SOURCES = ("t25_ec04_mag_orient_N600_s123", "t25_ec04_mag_orient_N600_s124", "t25_ec04_mag_orient_N600_s125",
                "t25_sweep_N100_s125", "t25_sweep_N200_s124", "t25_sweep_N200_s125", "t25_sweep_N400_s124",
                "t25_sweep_N600_s123")
DIAG_AMP_LAMBDA, DIAG_AMP_TAU = 1.0, 0.9


def diag_name(source: str) -> str:
    return f"t25_diag_amp_{source}"


# The paper's "GNN model x edge input" comparison (T25 arch jobs, 2026-11-30).  Columns of the 2 x 3 grid: no edge features /
# edge orientation only / complex coherency + orientation (the main design, 802-d); rows: GraphSAGE / EdgeGATConv.
# arm key -> (model key, arch of fr_train.Job, edge mode, edge-input key); the sixth cell is the sweep's N = 2000 EdgeGAT network.
ARCH_N, ARCH_EPOCHS = 2000, SWEEP_EPOCHS
ARCH_ARMS = {"gat_none": ("gat", "edgegat", "zero", "none"),
             "gat_orient": ("gat", "edgegat", "geom_orient", "orient"),
             "sage_none": ("sage", "graphsage", "zero", "none"),
             "sage_orient": ("sage", "graphsage", "geom_orient", "orient"),
             "sage_cohorient": ("sage", "graphsage", EDGE_FULL, "cohorient")}
ARCH_MODELS = {"gat": "EdgeGATConv", "sage": "GraphSAGE"}
ARCH_INPUTS = {"none": "no edge features", "orient": "edge orientation only", "cohorient": "complex coherency + orientation"}
ARCH_GRID = tuple((mk, ik) for mk in ("sage", "gat") for ik in ("none", "orient", "cohorient"))     # 2 x 3, row-major
# the cell of the grid -> its run group (seed-free name); the sixth cell is the reused sweep network
ARCH_GROUP = {("gat", "cohorient"): f"t25_sweep_N{ARCH_N}"}


def arch_name(arm: str, seed: int) -> str:
    return f"t25_arch_{arm}_N{ARCH_N}_s{seed}"


for _arm, (_mk, _a, _e, _ik) in ARCH_ARMS.items():
    ARCH_GROUP[(_mk, _ik)] = f"t25_arch_{_arm}_N{ARCH_N}"


def all_jobs(label_set: str = "v2", seeds=SEEDS) -> dict[str, JobSpec]:
    """Every job whose training seed is in `seeds`: main, the sweep (N 100..5000), EC-04 (N 600) for seeds 123-125, then
    (2026-11-27) the extra sweep seeds 126-130 at N <= 1000, the EC-04 N = 1000 arms and the diagnostics (seeds 123-125
    sources).  The first block is what the function returned before the additions, unchanged."""
    jobs: dict[str, JobSpec] = {}
    base = [s for s in seeds if s in SEEDS]
    for s in base:
        tr, va = _lists(MAIN_N, SPLITS_V2)
        jobs[main_name(s)] = JobSpec(main_name(s), "main", MAIN_N, s, MAIN_EPOCHS, EDGE_FULL, POOL2000, tr, va,
                                     label_set, "T25 main network: N 2000, 5000 epochs, one own record per structure")
    for n in SWEEP_N:
        for s in base:
            tr, va = _lists(n, splits_for_seed(s))
            jobs[sweep_name(n, s)] = JobSpec(sweep_name(n, s), "sweep", n, s, SWEEP_EPOCHS, EDGE_FULL, POOL5000,
                                             tr, va, label_set, f"T25 population-size sweep: N {n}, {SWEEP_EPOCHS} epochs, "
                                                                f"split draw {SPLIT_DRAW[s]}")
    for arm, edge in EC04_ARMS.items():
        for s in base:
            tr, va = _lists(EC04_N, splits_for_seed(s))
            jobs[ec04_name(arm, s)] = JobSpec(ec04_name(arm, s), "ec04", EC04_N, s, SWEEP_EPOCHS, edge, POOL5000, tr, va,
                                              label_set, f"T25 EC-04 edge-input ablation, N {EC04_N}: {EC04_LABEL[arm]}, "
                                                         f"split draw {SPLIT_DRAW[s]}")
    # ---- added 2026-11-27: extra small-N sweep seeds, EC-04 at N = 1000, zero-amplitude diagnostics
    for n in EXTRA_SWEEP_N:
        for s in [s for s in seeds if s in EXTRA_SEEDS]:
            tr, va = _lists(n, splits_for_seed(s))
            jobs[sweep_name(n, s)] = JobSpec(sweep_name(n, s), "sweep", n, s, SWEEP_EPOCHS, EDGE_FULL, POOL5000,
                                             tr, va, label_set, f"T25 population-size sweep: N {n}, {SWEEP_EPOCHS} epochs, "
                                                                f"split draw {SPLIT_DRAW[s]} (extra seed)")
    for n in EXTRA_BIG_N:                      # added 2026-12-01: seeds 126-127 at N = 2000 / 5000
        for s in [s for s in seeds if s in EXTRA_SEEDS_BIG_N]:
            tr, va = _lists(n, splits_for_seed(s))
            jobs[sweep_name(n, s)] = JobSpec(sweep_name(n, s), "sweep", n, s, SWEEP_EPOCHS, EDGE_FULL, POOL5000,
                                             tr, va, label_set, f"T25 population-size sweep: N {n}, {SWEEP_EPOCHS} epochs, "
                                                                f"split draw {SPLIT_DRAW[s]} (extra seed)")
    for n in EC04_EXTRA_N:
        for arm, edge in EC04_ARMS.items():
            for s in base:
                tr, va = _lists(n, splits_for_seed(s))
                jobs[ec04_name(arm, s, n)] = JobSpec(ec04_name(arm, s, n), "ec04", n, s, SWEEP_EPOCHS, edge, POOL5000, tr, va,
                                                     label_set, f"T25 EC-04 edge-input ablation, N {n}: {EC04_LABEL[arm]}, "
                                                                f"split draw {SPLIT_DRAW[s]}")
    for src in DIAG_SOURCES:
        if src in jobs:
            o = jobs[src]
            jobs[diag_name(src)] = JobSpec(diag_name(src), "diag", o.n, o.seed, o.epochs, o.edge, o.pool, o.train_list, o.val_list,
                                           label_set, f"T25 zero-amplitude diagnostic: {src} with shape loss signinv_amp "
                                                      f"(lambda {DIAG_AMP_LAMBDA}, tau {DIAG_AMP_TAU}); only the loss differs",
                                           extra={"shape_loss": "signinv_amp", "amp_lambda": DIAG_AMP_LAMBDA,
                                                  "amp_tau": DIAG_AMP_TAU, "diag_of": src})
    # ---- added 2026-11-30: the architecture x edge-input comparison (kind "arch"; the sweep's N = 2000 protocol per seed)
    for arm, (mk, arch, edge, ik) in ARCH_ARMS.items():
        for s in base:
            tr, va = _lists(ARCH_N, splits_for_seed(s))
            jobs[arch_name(arm, s)] = JobSpec(arch_name(arm, s), "arch", ARCH_N, s, ARCH_EPOCHS, edge, POOL5000, tr, va, label_set,
                                              f"T25 architecture x edge input, N {ARCH_N}: {ARCH_MODELS[mk]}, {ARCH_INPUTS[ik]} "
                                              f"(edge mode {edge}), split draw {SPLIT_DRAW[s]}", extra={"arch": arch})
    return jobs


# ------------------------------------------------------------------------------------------ T26 (added 2026-12-01)
# T26 edge-input / population-size / seed-vs-split ablation.  Separate registry (t26_jobs), so all_jobs() is unchanged;
# d_train merges it.  Every T26 job has the protocol of the T25 arch jobs (GraphSAGE) / t25_sweep_N<N> (EdgeGATConv): pool
# data/T25_pool5000, 1000 epochs, v2 labels, sign-invariant shape loss + 0.25 freq, 2 torch threads, one own record, best
# total validation loss.  Runs live in runs/T26/<name> (mocks: runs/T26_mock/<name>).  The job's model is extra["arch"];
# extra["split_draw"] is the split draw its train / val lists come from (recorded in config.json / run_summary.json as
# pipeline_options split_draw, with training_seed and t26_kind), so the training seed and the split draw are separable.
#
#   kind          names                                              N            seeds x draws                    runs
#   t26grid       t26_grid_<model>_<input>_N2000_s<seed>             2000         123-125, draw = seed - 123       2 x 5 x 3 = 30
#                 input in coh (cpsd_full 800-d), real (cpsd_real 400-d), mag (cpsd_mag 400-d), realorient (cpsd_real_orient
#                 402-d), magorient (cpsd_mag_orient 402-d).  The grid's other three inputs (none, orient, cohorient) are the
#                 T25 arch runs and t25_sweep_N2000 (t26_run_of).
#   t26nsweep     t26_nsweep_<model>_<input>_N<N>_s<seed>             400/1000/2000  123-127, draw = seed - 123      45 - 12 reused = 33
#                 cells (sage, orient), (sage, cohorient), (gat, orient).  Reused (identical jobs): t25_arch_<cell>_N2000_s123-125
#                 (9) and t25_ec04_orient_N1000_s123-125 (3, = gat orient N1000).
#   t26seedsplit  t26_seedsplit_d<draw>_N600_s<seed>  EdgeGATConv cpsd_full_orient, N 600: draw 0 x seeds 124-127 and seed 123
#                 x draws 1-4 (8 runs); seed 123 x draw 0 is t25_sweep_N600_s123.
# model: sage (GraphSAGE) | gat (EdgeGATConv).  Total 71 new runs.
T26_RUNS = REPO / "runs" / "T26"
T26_MOCK_RUNS = REPO / "runs" / "T26_mock"
T26_KINDS = ("t26grid", "t26nsweep", "t26seedsplit")
T26_ARCH = {"sage": "graphsage", "gat": "edgegat"}
T26_MODELS = ARCH_MODELS                                     # sage -> GraphSAGE, gat -> EdgeGATConv
T26_INPUTS = {"none": "zero", "orient": "geom_orient", "coh": "cpsd_full", "real": "cpsd_real", "mag": "cpsd_mag",
              "cohorient": EDGE_FULL, "realorient": "cpsd_real_orient", "magorient": "cpsd_mag_orient"}
T26_INPUT_LABEL = {"none": "no edge features", "orient": "orientation (2-d)", "coh": "complex coherency (800-d)",
                   "real": "coherency real part (400-d)", "mag": "coherency magnitude (400-d)",
                   "cohorient": "complex coherency + orientation (802-d)", "realorient": "real part + orientation (402-d)",
                   "magorient": "magnitude + orientation (402-d)"}
T26_GRID_N, T26_GRID_SEEDS = 2000, (123, 124, 125)
T26_GRID_NEW = ("coh", "real", "mag", "realorient", "magorient")
T26_NSWEEP_CELLS = (("sage", "orient"), ("sage", "cohorient"), ("gat", "orient"))
T26_NSWEEP_N = (400, 1000, 2000)
T26_NSWEEP_SEEDS = (123, 124, 125, 126, 127)
T26_SEEDSPLIT_N = 600
T26_SEEDSPLIT = ((124, 0), (125, 0), (126, 0), (127, 0), (123, 1), (123, 2), (123, 3), (123, 4))   # (training seed, split draw)
T26_EPOCHS = SWEEP_EPOCHS


def t26_grid_name(mk: str, ik: str, seed: int, n: int = T26_GRID_N) -> str:
    return f"t26_grid_{mk}_{ik}_N{n}_s{seed}"


def t26_nsweep_name(mk: str, ik: str, n: int, seed: int) -> str:
    return f"t26_nsweep_{mk}_{ik}_N{n}_s{seed}"


def t26_seedsplit_name(seed: int, draw: int, n: int = T26_SEEDSPLIT_N) -> str:
    return f"t26_seedsplit_d{draw}_N{n}_s{seed}"


def t25_equivalent(mk: str, ik: str, n: int, seed: int, draw: int | None = None) -> str | None:
    """The existing T25 run that IS the job (model mk, input ik, N n, training seed, split draw; draw None = the seed's own
    draw), or None.  Same pool, epochs, labels, loss, lists and seed: the arch runs (N 2000, seeds 123-125), the sweep's
    EdgeGAT cpsd_full_orient runs, the EC-04 EdgeGAT runs (N 600 / 1000, seeds 123-125)."""
    if draw is not None and SPLIT_DRAW.get(int(seed)) != int(draw):
        return None
    jobs = all_jobs("v2", tuple(SPLIT_DRAW))
    cand = []
    if mk == "gat" and ik == "cohorient":
        cand.append(sweep_name(n, seed))
    if n == ARCH_N:
        cand += [arch_name(arm, seed) for arm, (m, _a, _e, i) in ARCH_ARMS.items() if (m, i) == (mk, ik)]
    if mk == "gat":
        cand += [ec04_name(arm, seed, n) for arm, e in EC04_ARMS.items() if e == T26_INPUTS[ik]]
    for c in cand:
        if c in jobs and jobs[c].edge == T26_INPUTS[ik] and jobs[c].n == n and jobs[c].epochs == T26_EPOCHS \
                and jobs[c].extra.get("arch", "edgegat") == T26_ARCH[mk]:
            return c
    return None


def t26_run_of(mk: str, ik: str, n: int, seed: int, draw: int | None = None) -> str:
    """The run of a T26 cell (grid / N sweep): the reused T25 run where it is the identical job, else the T26 name."""
    t25 = t25_equivalent(mk, ik, n, seed, draw)
    if t25:
        return t25
    return t26_grid_name(mk, ik, seed, n) if (n == T26_GRID_N and ik in T26_GRID_NEW) else t26_nsweep_name(mk, ik, n, seed)


def t26_seedsplit_run_of(seed: int, draw: int) -> str:
    """The run of training seed x split draw at N 600 (EdgeGAT cpsd_full_orient): t25_sweep_N600_s<seed> when draw is the
    seed's own draw (SPLIT_DRAW), else t26_seedsplit_d<draw>_N600_s<seed>."""
    return t25_equivalent("gat", "cohorient", T26_SEEDSPLIT_N, seed, draw) or t26_seedsplit_name(seed, draw)


def _t26_spec(name: str, kind: str, mk: str, ik: str, n: int, seed: int, draw: int, label_set: str, note: str,
              epochs: int = T26_EPOCHS) -> JobSpec:
    tr, va = _lists(n, draw_dir(draw))
    return JobSpec(name, kind, n, seed, epochs, T26_INPUTS[ik], POOL5000, tr, va, label_set,
                   f"{note}: {T26_MODELS[mk]}, {T26_INPUT_LABEL[ik]} (edge mode {T26_INPUTS[ik]}), N {n}, training seed {seed}, "
                   f"split draw {draw}",
                   extra={"arch": T26_ARCH[mk], "split_draw": int(draw), "t26_kind": kind, "t26_model": mk, "t26_input": ik})


def t26_jobs(label_set: str = "v2") -> dict[str, JobSpec]:
    """The 71 T26 jobs (30 t26grid, 33 t26nsweep, 8 t26seedsplit); reused T25 runs are not jobs here."""
    jobs: dict[str, JobSpec] = {}
    for mk in ("sage", "gat"):
        for ik in T26_GRID_NEW:
            for s in T26_GRID_SEEDS:
                nm = t26_grid_name(mk, ik, s)
                jobs[nm] = _t26_spec(nm, "t26grid", mk, ik, T26_GRID_N, s, SPLIT_DRAW[s], label_set, "T26 model x edge input grid")
    for mk, ik in T26_NSWEEP_CELLS:
        for n in T26_NSWEEP_N:
            for s in T26_NSWEEP_SEEDS:
                if t25_equivalent(mk, ik, n, s) is None:
                    nm = t26_nsweep_name(mk, ik, n, s)
                    jobs[nm] = _t26_spec(nm, "t26nsweep", mk, ik, n, s, SPLIT_DRAW[s], label_set, "T26 population-size sweep")
    for s, d in T26_SEEDSPLIT:
        nm = t26_seedsplit_name(s, d)
        jobs[nm] = _t26_spec(nm, "t26seedsplit", "gat", "cohorient", T26_SEEDSPLIT_N, s, d, label_set,
                             "T26 training seed vs split draw")
    return jobs


def t26_mock_jobs(label_set: str = "v2") -> dict[str, JobSpec]:
    """Tiny T26 jobs (kind "mock", N 100, 3 epochs, runs/T26_mock): every new grid input for both models (seed 123, draw 0),
    one N-sweep cell per model on an extra seed's draw (126 -> 3, 127 -> 4), and two seed-split jobs (seed 123 x draw 3,
    seed 125 x draw 0).  The extra carries the real kind as t26_kind."""
    tag = "" if label_set == "orig" else f"_{label_set}"
    out: dict[str, JobSpec] = {}

    def add(nm, kind, mk, ik, s, d):
        sp = _t26_spec(nm, kind, mk, ik, 100, s, d, label_set, f"T26 mock of {kind}", epochs=3)
        out[nm] = dataclasses.replace(sp, kind="mock")

    for mk in ("sage", "gat"):
        for ik in T26_GRID_NEW:
            add(f"t26m_grid_{mk}_{ik}{tag}_N100_s123", "t26grid", mk, ik, 123, 0)
    add(f"t26m_nsweep_sage_orient{tag}_N100_s126", "t26nsweep", "sage", "orient", 126, 3)
    add(f"t26m_nsweep_sage_cohorient{tag}_N100_s127", "t26nsweep", "sage", "cohorient", 127, 4)
    add(f"t26m_nsweep_gat_orient{tag}_N100_s127", "t26nsweep", "gat", "orient", 127, 4)
    add(f"t26m_seedsplit_d3{tag}_N100_s123", "t26seedsplit", "gat", "cohorient", 123, 3)
    add(f"t26m_seedsplit_d0{tag}_N100_s125", "t26seedsplit", "gat", "cohorient", 125, 0)
    return out


T26_RESULTS = REPO / "results" / "T26_ablation"


def t26_out_dir(analysis: str) -> Path:
    """results/T26_ablation/<analysis> (mock: results/T26_ablation/_mock/<analysis>)."""
    p = (T26_RESULTS / "_mock" if _MOCK else T26_RESULTS) / analysis
    p.mkdir(parents=True, exist_ok=True)
    return p


def default_run_root(spec_or_name) -> Path:
    """Where a job's run folder lives: runs/T26(_mock) for t26_ / t26m_ names, runs/T25_mock for other mocks, runs/T25."""
    nm = spec_or_name if isinstance(spec_or_name, str) else spec_or_name.name
    if nm.startswith("t28m_"):
        return T28_MOCK_RUNS
    if nm.startswith("t28_"):
        return T28_RUNS
    if nm.startswith("t27m_"):                                  # T27 (2026-12-02)
        return T27_MOCK_RUNS
    if nm.startswith("t27_"):
        return T27_RUNS
    if nm.startswith("t26m_"):
        return T26_MOCK_RUNS
    if nm.startswith("t26_"):
        return T26_RUNS
    kind = None if isinstance(spec_or_name, str) else spec_or_name.kind
    return T25_MOCK_RUNS if (kind == "mock" or nm.startswith("t25m_")) else T25_RUNS


def mock_jobs(label_set: str = "orig") -> dict[str, JobSpec]:
    """Tiny jobs, 3 epochs, N = 100 of the real lists: the main network (draw 0, data/T13/trainval_N2000), the sweep at
    every split draw (seeds 123-125 -> draws 0-2, data/T25_pool5000), each EC-04 arm on seed 124's draw, and (WP-C) the
    two mask arms on the mask pilot's structures (d_mask_train.mock_specs; left out while there is no pilot)."""
    tag = "" if label_set == "orig" else f"_{label_set}"
    out = {}
    tr, va = _lists(100, SPLITS_V2)
    nm = f"t25m_main{tag}_N100_s123"
    out[nm] = JobSpec(nm, "mock", 100, 123, 3, EDGE_FULL, POOL2000, tr, va, label_set, "T25 mock of main (draw 0)")
    for s in SEEDS:
        tr, va = _lists(100, splits_for_seed(s))
        nm = f"t25m_sweep{tag}_N100_s{s}"
        out[nm] = JobSpec(nm, "mock", 100, s, 3, EDGE_FULL, POOL5000, tr, va, label_set,
                          f"T25 mock of sweep (draw {SPLIT_DRAW[s]})")
    for arm, edge in EC04_ARMS.items():
        tr, va = _lists(100, splits_for_seed(124))
        nm = f"t25m_ec04_{arm}{tag}_N100_s124"
        out[nm] = JobSpec(nm, "mock", 100, 124, 3, edge, POOL5000, tr, va, label_set, f"T25 mock of ec04 {arm} (draw 1)")
    if (HERE / "d_mask_train.py").exists():
        import d_mask_train
        out.update({sp.name: sp for sp in d_mask_train.mock_specs(label_set)})
    return out


def mock_arch_jobs(label_set: str = "orig") -> dict[str, JobSpec]:
    """Tiny jobs of the architecture x edge-input arms (kind "mock", extra["arch"]): N = 100, 3 epochs, seed 123 (draw 0), the
    sweep's pool.  Not part of mock_jobs() (so `d_train --mock` is unchanged); d_train --mock --names <these> trains them."""
    tag = "" if label_set == "orig" else f"_{label_set}"
    out = {}
    tr, va = _lists(100, splits_for_seed(123))
    for arm, (mk, arch, edge, ik) in ARCH_ARMS.items():
        nm = f"t25m_arch_{arm}{tag}_N100_s123"
        out[nm] = JobSpec(nm, "mock", 100, 123, 3, edge, POOL5000, tr, va, label_set,
                          f"T25 mock of arch {arm} ({ARCH_MODELS[mk]}, {ARCH_INPUTS[ik]})", extra={"arch": arch})
    return out


# ------------------------------------------------------------------------------------------ T27 (added 2026-12-02)
# T27 "orientation redo": the paper's downstream analyses with the decided main network EdgeGATConv + edge orientation only
# (geom_orient, 2-d: cos / sin of the edge angle; docs/PAPER_DECISIONS.md 2026-12-02).  Everything else is the T25 protocol (one
# own record per training structure, v2 labels, sign-invariant shape loss + 0.25 x frequency MSE, best total validation loss =
# best_model, best_shape_model and last_model also saved, hidden 32 / 3 layers / 4 heads, 2 torch threads).  Separate registry
# (t27_jobs), so all_jobs() and t26_jobs() are unchanged; d_train merges it.  Runs in runs/T27/<name> (mocks: runs/T27_mock),
# results in results/T27_downstream_orient/<analysis>/ (mocks: results/T27_downstream_orient/_mock/<analysis>/).
#
#   kind      names                       N            epochs  seeds     splits, pool
#   t27main   t27_main_N2000_s<seed>      2000         5000    123-125   draw 0 for every seed, data/T13/trainval_N2000 (as t25_main)
#   t27sweep  t27_sweep_N<N>_s<seed>      100..5000    1000    123-127   per-seed draw (SPLIT_DRAW), data/T25_pool5000 (as t25_sweep)
#   t27mask   t27_mask_N2000_s<seed>      2000         1000    123-125   per-seed draw; the T25 mask arm (t25_mask_v2: sparse layouts,
#             data/T25_mask pools 0-3, validation on pool 0, node input psd 400-d) with geom_orient edges.  No maskflag arm.
#
# Reuse: a t27sweep job whose protocol (model, edge mode, N, training seed, epochs, pool, train / val lists, labels, shape loss,
# node input, record pools: _t27_protocol) equals an existing T25 / T26 job IS that run (t27_reuse_map; 18 of the 40: the T26
# N-sweep EdgeGATConv orientation runs, t25_arch_gat_orient_N2000 and t25_ec04_orient_N600 / N1000).  The T27 name stays the
# name every table carries (run / group columns); resolve_run maps it to the reused folder (t27_run_of).  The reused folders'
# config.json / run_summary.json are checked against the job by d_train --t27-reuse-check.
# Each new T27 job records pipeline_options split_draw / training_seed / t27_kind (Job.extra["record"]), so t27main's seeds 124 /
# 125 (draw 0, not their sweep draw) carry their real draw.  The data/T25_mask samples hold edge_attr_geom (copied from the
# dense sample, never propagated: d_mask_common), from which the loader builds geom_orient in memory; nothing is rewritten.
T27_RUNS = REPO / "runs" / "T27"
T27_MOCK_RUNS = REPO / "runs" / "T27_mock"
T27_RESULTS = REPO / "results" / "T27_downstream_orient"
T27_KINDS = ("t27main", "t27sweep", "t27mask")
T27_EDGE = "geom_orient"
T27_SEEDS = (123, 124, 125)
T27_SWEEP_SEEDS = (123, 124, 125, 126, 127)
T27_SWEEP_N = SWEEP_N
T27_MOCK_N = 100
T27_MOCK_EPOCHS = 3


def t27_main_name(seed: int) -> str:
    return f"t27_main_N{MAIN_N}_s{seed}"


def t27_sweep_name(n: int, seed: int) -> str:
    return f"t27_sweep_N{n}_s{seed}"


def t27_mask_name(seed: int) -> str:
    return f"t27_mask_N{MAIN_N}_s{seed}"


def _t27_protocol(s: JobSpec) -> tuple:
    """What makes two jobs the same training run (the name, kind, note and bookkeeping extras do not)."""
    return (s.extra.get("arch", "edgegat"), s.edge, int(s.n), int(s.seed), int(s.epochs), str(Path(s.pool)),
            str(Path(s.train_list)), str(Path(s.val_list)), s.label_set, s.extra.get("shape_loss", "signinv"),
            s.extra.get("node_feature_mode", "psd"), tuple(str(Path(p)) for p in (s.extra.get("pools") or ())))


def _t27_extra(kind: str, draw: int, **more) -> dict:
    return {"arch": "edgegat", "split_draw": int(draw), "t27_kind": kind, **more}


def _t27_main_specs(label_set: str) -> dict[str, JobSpec]:
    tr, va = _lists(MAIN_N, draw_dir(0))
    return {t27_main_name(s): JobSpec(t27_main_name(s), "t27main", MAIN_N, s, MAIN_EPOCHS, T27_EDGE, POOL2000, tr, va, label_set,
                                      f"T27 main network: EdgeGATConv, orientation only (geom_orient, 2-d), N {MAIN_N}, "
                                      f"{MAIN_EPOCHS} epochs, split draw 0, one own record per structure",
                                      extra=_t27_extra("t27main", 0))
            for s in T27_SEEDS}


def _t27_sweep_specs(label_set: str) -> dict[str, JobSpec]:
    out = {}
    for n in T27_SWEEP_N:
        for s in T27_SWEEP_SEEDS:
            tr, va = _lists(n, splits_for_seed(s))
            out[t27_sweep_name(n, s)] = JobSpec(t27_sweep_name(n, s), "t27sweep", n, s, SWEEP_EPOCHS, T27_EDGE, POOL5000, tr, va,
                                                label_set, f"T27 population-size sweep: EdgeGATConv, orientation only (geom_orient), "
                                                           f"N {n}, {SWEEP_EPOCHS} epochs, split draw {SPLIT_DRAW[s]}",
                                                extra=_t27_extra("t27sweep", SPLIT_DRAW[s]))
    return out


def _t27_mask_specs(label_set: str) -> dict[str, JobSpec]:
    import d_mask_common as M
    pools = [str(p) for p in M.pool_dirs(M.DATA_ROOT)]
    out = {}
    for s in T27_SEEDS:
        tr, va = _lists(MAIN_N, splits_for_seed(s))
        out[t27_mask_name(s)] = JobSpec(t27_mask_name(s), "t27mask", MAIN_N, s, SWEEP_EPOCHS, T27_EDGE, Path(pools[0]), tr, va,
                                        label_set, f"T27 mask arm: the T25 mask arm (4 sparse sensor-layout pools of data/T25_mask, "
                                                   f"node PSD 400-d, validation on pool 0) with geom_orient edges, N {MAIN_N}, "
                                                   f"{SWEEP_EPOCHS} epochs, split draw {SPLIT_DRAW[s]}",
                                        extra=_t27_extra("t27mask", SPLIT_DRAW[s], pools=pools, node_feature_mode="psd", arm="mask"))
    return out


def _t27_mock_lists() -> tuple[Path, Path]:
    """Train / val lists of the mask pilot's 20 structures for the T27 mask mock (runs/T27_mock/_lists; one validation
    structure per Ng, its last - the rule of d_mask_train.mock_lists, written to T27's own folder)."""
    import d_mask_common as M
    names = sorted(p.name for p in M.pool_dir(M.PILOT_ROOT, 0).glob("*.npz"))
    if not names:
        raise FileNotFoundError(f"no mask pilot in {M.PILOT_ROOT}")
    va = [[x for x in names if f"_Ng{g}_" in x][-1] for g in C.NG_VALUES]
    tr = [x for x in names if x not in va]
    d = T27_MOCK_RUNS / "_lists"
    d.mkdir(parents=True, exist_ok=True)
    out = d / "mask_pilot_train.txt", d / "mask_pilot_val.txt"
    for p, lst in zip(out, (tr, va)):
        p.write_text("".join(x + "\n" for x in lst), encoding="utf-8")
    return out


def _t27_mock_sweep_specs(label_set: str) -> dict[str, JobSpec]:
    tag = "" if label_set == "orig" else f"_{label_set}"
    out = {}
    for s in (123, 124, 125):
        nm = f"t27m_sweep{tag}_N{T27_MOCK_N}_s{s}"
        tr, va = _lists(T27_MOCK_N, splits_for_seed(s))
        out[nm] = JobSpec(nm, "mock", T27_MOCK_N, s, T27_MOCK_EPOCHS, T27_EDGE, POOL5000, tr, va, label_set,
                          f"T27 mock of t27sweep (draw {SPLIT_DRAW[s]})", extra=_t27_extra("t27sweep", SPLIT_DRAW[s]))
    return out


def _t27_mock_specs(label_set: str) -> dict[str, JobSpec]:
    """Every T27 mock (new and reused): main (N 100, draw 0, seeds 123 and 124 - seed 124 checks that the main network stays on
    draw 0), sweep (N 100, seeds 123-125 on draws 0-2; s123 is the T25 mock t25m_arch_gat_orient_<ls>_N100_s123 by protocol, which
    exercises the reuse path) and the mask arm on the mask pilot (data/T25_mask_pilot, seeds 123 and 124).  3 epochs."""
    import d_mask_common as M
    tag = "" if label_set == "orig" else f"_{label_set}"
    out = {}
    tr, va = _lists(T27_MOCK_N, draw_dir(0))
    for s in (123, 124):
        nm = f"t27m_main{tag}_N{T27_MOCK_N}_s{s}"
        out[nm] = JobSpec(nm, "mock", T27_MOCK_N, s, T27_MOCK_EPOCHS, T27_EDGE, POOL2000, tr, va, label_set,
                          "T27 mock of t27main (draw 0)", extra=_t27_extra("t27main", 0))
    out.update(_t27_mock_sweep_specs(label_set))
    if M.pool_dir(M.PILOT_ROOT, 0).is_dir():
        mtr, mva = _t27_mock_lists()
        pools = [str(p) for p in M.pool_dirs(M.PILOT_ROOT)]
        n = len(read_csv_lines(mtr)) + len(read_csv_lines(mva))
        for s in (123, 124):
            nm = f"t27m_mask{tag}_N{n}_s{s}"
            out[nm] = JobSpec(nm, "mock", n, s, T27_MOCK_EPOCHS, T27_EDGE, Path(pools[0]), mtr, mva, label_set,
                              "T27 mock of t27mask (mask pilot)",
                              extra=_t27_extra("t27mask", SPLIT_DRAW[s], pools=pools, node_feature_mode="psd", arm="mask"))
    return out


_T27_REUSE_CACHE: dict = {}


def t27_reuse_candidates(label_set: str = "v2", mock: bool = False) -> dict[str, list[str]]:
    """t27sweep name (mock: t27m_sweep name) -> every registered T25 / T26 job (mock: T25 / T26 mock job) of the same protocol."""
    key = (label_set, bool(mock))
    if key not in _T27_REUSE_CACHE:
        if mock:
            specs = _t27_mock_sweep_specs(label_set)
            reg = {**mock_arch_jobs(label_set), **t26_mock_jobs(label_set)}
        else:
            specs = _t27_sweep_specs(label_set)
            reg = {**all_jobs(label_set, tuple(SPLIT_DRAW)), **t26_jobs(label_set)}
        index: dict[tuple, list[str]] = {}
        for nm, s in reg.items():
            index.setdefault(_t27_protocol(s), []).append(nm)
        _T27_REUSE_CACHE[key] = {nm: sorted(index[_t27_protocol(s)]) for nm, s in specs.items() if _t27_protocol(s) in index}
    return _T27_REUSE_CACHE[key]


def t27_reuse_map(label_set: str = "v2", mock: bool = False) -> dict[str, str]:
    """t27sweep name -> the existing run it IS (the first candidate in name order; t25_* before t26_*)."""
    return {k: v[0] for k, v in t27_reuse_candidates(label_set, mock).items()}


def t27_run_of(name: str, label_set: str = "v2") -> str:
    """The run folder name behind a T27 name: the reused T25 / T26 run (mock: T25 / T26 mock run) where the job is identical to
    one, else the name itself.  Any other name is returned unchanged."""
    if name.startswith("t27_"):
        return t27_reuse_map(label_set).get(name, name)
    if name.startswith("t27m_"):
        return t27_reuse_map(label_set, mock=True).get(name, name)
    return name


def t27_all_specs(label_set: str = "v2") -> dict[str, JobSpec]:
    """Every T27 job, new AND reused (the 3 + 40 + 3 of the design); t27_jobs() is the new ones."""
    return {**_t27_main_specs(label_set), **_t27_sweep_specs(label_set), **_t27_mask_specs(label_set)}


def t27_jobs(label_set: str = "v2") -> dict[str, JobSpec]:
    """The T27 jobs to train: t27main (3), t27sweep without the reused runs (22 of 40), t27mask (3)."""
    reused = t27_reuse_map(label_set)
    return {n: s for n, s in t27_all_specs(label_set).items() if n not in reused}


def t27_mock_jobs(label_set: str = "v2") -> dict[str, JobSpec]:
    """The T27 mocks to train (kind "mock", N 100 / the pilot's 20, 3 epochs, runs/T27_mock): _t27_mock_specs minus the reused."""
    reused = t27_reuse_map(label_set, mock=True)
    return {n: s for n, s in _t27_mock_specs(label_set).items() if n not in reused}


def t27_group_names(group: str, label_set: str = "v2") -> list[str]:
    """The T27 names of a --group (t27main | t27sweep | t27mask | t27mock), every one, reused or not, in registry order."""
    if group == "t27mock":
        return list(_t27_mock_specs(label_set))
    kind = {"t27main": "t27main", "t27sweep": "t27sweep", "t27mask": "t27mask"}[group]
    return [n for n, s in t27_all_specs(label_set).items() if s.kind == kind]


def t27_results_root() -> Path:
    return T27_RESULTS / "_mock" if _MOCK else T27_RESULTS


def t27_out_dir(analysis: str) -> Path:
    """results/T27_downstream_orient/<analysis> (mock: results/T27_downstream_orient/_mock/<analysis>)."""
    p = t27_results_root() / analysis
    p.mkdir(parents=True, exist_ok=True)
    return p


def use_t27_results() -> None:
    """Point this module's out_dir() / results_root() at results/T27_downstream_orient (mock: its _mock/): the stages' --results
    T27.  Called once in a stage's main(), after set_mock; worker processes never write through out_dir."""
    global out_dir, results_root
    out_dir, results_root = t27_out_dir, t27_results_root


# T28 outer-girder-only mask arm.  Kept separate from every prior registry.
T28_RUNS = REPO / "runs" / "T28"
T28_MOCK_RUNS = REPO / "runs" / "T28_mock"
T28_RESULTS = REPO / "results" / "T28_outer_budget"
T28_KINDS = ("t28mask",)


def t28_jobs(label_set: str = "v2") -> dict[str, JobSpec]:
    import dataclasses
    import d_mask_common as M
    out = {}
    for seed, old in ((s, _t27_mask_specs(label_set)[t27_mask_name(s)]) for s in T27_SEEDS):
        name = f"t28_mask_outer_N2000_s{seed}"
        pools = [str(p) for p in M.pool_dirs(M.T28_DATA_ROOT)]
        extra = {**old.extra, "t28_kind": "t28mask", "pools": pools}
        extra.pop("t27_kind", None)
        out[name] = dataclasses.replace(old, name=name, kind="t28mask", pool=Path(pools[0]),
                                        note=f"T28 outer-only mask arm: 4 sparse outer layouts (k=1..8), PSD 400-d, "
                                             f"validation on pool 0, geom_orient edges, N 2000, 1000 epochs, "
                                             f"split draw {SPLIT_DRAW[seed]}", extra=extra)
    return out


def t28_mock_jobs(label_set: str = "v2") -> dict[str, JobSpec]:
    import dataclasses
    import d_mask_common as M
    names = sorted(p.name for p in M.pool_dir(M.T28_PILOT_ROOT, 0).glob("*.npz"))
    if not names:
        return {}
    val = [[x for x in names if f"_Ng{g}_" in x][-1] for g in C.NG_VALUES]
    train = [x for x in names if x not in val]
    lists = T28_MOCK_RUNS / "_lists"
    lists.mkdir(parents=True, exist_ok=True)
    tr, va = lists / "train.txt", lists / "val.txt"
    tr.write_text("".join(x + "\n" for x in train), encoding="utf-8")
    va.write_text("".join(x + "\n" for x in val), encoding="utf-8")
    old = _t27_mask_specs(label_set)[t27_mask_name(123)]
    pools = [str(p) for p in M.pool_dirs(M.T28_PILOT_ROOT)]
    name = f"t28m_mask_outer_N{len(names)}_s123"
    extra = {**old.extra, "t28_kind": "t28mask", "pools": pools}
    extra.pop("t27_kind", None)
    return {name: dataclasses.replace(old, name=name, kind="mock", n=len(names), epochs=3, pool=Path(pools[0]),
                                      train_list=tr, val_list=va, note="T28 outer mask pilot mock",
                                      extra=extra)}


def t28_group_names(group: str, label_set: str = "v2") -> list[str]:
    return list(t28_mock_jobs(label_set) if group == "t28mock" else t28_jobs(label_set))


def t28_results_root() -> Path:
    return T28_RESULTS / "_mock" if _MOCK else T28_RESULTS


def t28_out_dir(analysis: str) -> Path:
    p = t28_results_root() / analysis
    p.mkdir(parents=True, exist_ok=True)
    return p


def use_t28_results() -> None:
    global out_dir, results_root
    out_dir, results_root = t28_out_dir, t28_results_root


# ------------------------------------------------------------------------------------------ run resolution
def resolve_run(name: str) -> Path:
    """A run folder from its name (T25 runs, T25 mock runs, the earlier runs/ec) or an explicit path."""
    p = Path(name)
    if p.is_absolute() and p.exists():
        return p
    if name.startswith(("t28_", "t28m_")):
        root = T28_MOCK_RUNS if name.startswith("t28m_") else T28_RUNS
        if (root / name).exists():
            return root / name
        raise FileNotFoundError(root / name)
    if name.startswith(("t27_", "t27m_")):                     # T27 (2026-12-02): the T27 name, or the reused run it maps to
        target = t27_run_of(name)
        for root in (T27_RUNS, T27_MOCK_RUNS, T25_RUNS, T26_RUNS, T25_MOCK_RUNS, T26_MOCK_RUNS):
            if (root / target).exists():
                return root / target
        raise FileNotFoundError(f"no run folder {target!r} (T27 name {name!r}) under runs/T27(_mock), runs/T25(_mock) or runs/T26(_mock)")
    for root in (runs_root(), T25_RUNS, T25_MOCK_RUNS, EC_RUNS, REPO / "runs", T26_RUNS, T26_MOCK_RUNS):   # T26 roots: 2026-12-01
        if (root / name).exists():
            return root / name
    raise FileNotFoundError(f"no run folder {name!r} under runs/T25, runs/T25_mock, runs/ec, runs/T26 or runs/T26_mock")


def run_group(name: str) -> str:
    """The run name without its seed (t25_sweep_N600_s123 -> t25_sweep_N600): the unit seed spread is reported over."""
    import re
    return re.sub(r"_s\d+$", "", name)


def run_seed(name: str) -> int | None:
    import re
    m = re.search(r"_s(\d+)$", name)
    return int(m.group(1)) if m else None


def node_mode(run_dir: Path, ckpt: str | None = None) -> str:
    """The node input a run was trained on: config.json pipeline_options.node_feature_mode (default "psd"); with
    `ckpt`, checked against that checkpoint's node_feat_dim (401 <=> psd_mask)."""
    cj = Path(run_dir) / "config.json"
    mode = "psd"
    if cj.exists():
        mode = (json.loads(cj.read_text(encoding="utf-8")).get("pipeline_options") or {}).get("node_feature_mode") or "psd"
    if ckpt is not None and (Path(run_dir) / "checkpoints" / f"{ckpt}.pt").exists():
        dim = ckpt_info(run_dir, ckpt)["node_dim"]
        if (dim == 401) != (mode == "psd_mask"):
            raise RuntimeError(f"{run_dir}: node mode {mode!r} but checkpoint node_feat_dim {dim}")
    return mode


def node_input(x: np.ndarray, mode: str, measured=None) -> np.ndarray:
    """A network's node input from in-memory 400-d features: x itself for "psd"; for "psd_mask" x plus the measured
    flag (1 at the node indices `measured`, 0 elsewhere; measured=None = every node measured)."""
    if mode == "psd":
        return x
    if mode == "psd_mask":
        import EdgeGATConv_Modal_GNN as eg
        return eg.append_node_flag(x, measured)
    raise ValueError(f"node mode {mode!r} has no in-memory input builder")


def ckpt_info(run_dir: Path, ckpt: str = "best_model") -> dict:
    """Edge mode, dims and epoch of a stored checkpoint (the run's own record of what it was trained on)."""
    import torch
    ck = torch.load(Path(run_dir) / "checkpoints" / f"{ckpt}.pt", map_location="cpu", weights_only=False)
    cfg = ck["config"]
    arch = ckpt_arch(cfg)
    # a GraphSAGE config has no node_feat_dim: its node input is the 400 PSD bins (expected_n_freq)
    node_dim = cfg["node_feat_dim"] if arch == "edgegat" else cfg["expected_n_freq"]
    return {"edge": cfg.get("edge_feature_mode"), "edge_dim": int(cfg["edge_feat_dim"]), "node_dim": int(node_dim),
            "epoch": int(ck.get("epoch", -1)), "val_loss": float(ck.get("val_loss", float("nan"))), "arch": arch}


def ckpt_arch(cfg: dict) -> str:
    """"graphsage" for a GraphSAGE_Modal_GNN.TrainingConfig dict (it has gnn_hid), "edgegat" for EdgeGAT's (hidden_dim)."""
    return "graphsage" if "gnn_hid" in cfg else "edgegat"


# ------------------------------------------------------------------------------------------ test sets
@dataclass(frozen=True)
class TestSet:
    name: str
    dir: Path
    base: int | None              # excitation base: SeedSequence([base, structure index]); None = unknown (pass --exc-base)
    t_total: float = 60.0
    sealed: bool = False


def _samples_dir(d: Path) -> Path:
    return d / "samples" if (d / "samples").is_dir() else d


def test_sets() -> dict[str, TestSet]:
    t22 = ("test_T30", "test_noise_a020", "test_noise_a050", "test_noise_a100", "test_col1", "test_col2", "test_nb",
           "test_rho05", "test_rho09", "test_rho10")
    out = {"paper_varexc": TestSet("paper_varexc", DATA / "T11" / "paper_varexc" / "samples", 20261126),
           "paper_varexc_T120": TestSet("paper_varexc_T120", DATA / "T13" / "paper_varexc_T120" / "samples", 20261126, 120.0)}
    for k in t22:
        out[k] = TestSet(k, DATA / "T22" / k / "samples", 20261126, 30.0 if k == "test_T30" else 60.0)
    # sealed sets (WP-A): scored once, at the end; the base is read from the folder's meta.json if it has one
    # T26_sealed_in added 2026-12-04, when the user fixed the recommended configuration: scored once (t27main, best_model)
    for k in ("T24_unseen_in", "T24_unseen_out", "T26_sealed_in"):
        d = _samples_dir(DATA / k)
        base = None
        for meta in (DATA / k / "meta.json", DATA / k / "prepare_summary.json"):
            if meta.exists():
                base = json.loads(meta.read_text(encoding="utf-8")).get("base")
        out[k] = TestSet(k, d, int(base) if base else None, sealed=True)
    return out


DROPPED_NO_LABEL: dict[str, list[str]] = {}     # set name -> samples left out: the label set has no labels for them


def label_filter(files: list[Path], label_set: str, set_name: str = "") -> list[Path]:
    """`files` without the structures `label_set` has no labels for (label_sets.available; under v2 that is only T5
    fresh_test sample_0117, which no T25 test set holds).  Only Ng = 2 samples can need the v2 override, so only those
    are opened.  The dropped names are logged and kept in DROPPED_NO_LABEL[set_name]."""
    if label_set == "orig":
        return list(files)
    import label_sets as LS
    keep, drop = [], []
    for f in files:
        (keep if "_Ng2_" not in Path(f).name or LS.available(f, label_set) else drop).append(f)
    DROPPED_NO_LABEL[set_name or "?"] = [Path(f).name for f in drop]
    if drop:
        log(f"[labels] {set_name}: {len(drop)} structure(s) without {label_set} labels left out: "
            + ", ".join(Path(f).name for f in drop))
    return keep


def test_files(name_or_dir: str, limit: int | None = None, label_set: str | None = None) -> list[Path]:
    """The structures of a test set: the 500 paper test names (data/splits/test.txt) for the paper-structure sets,
    every *.npz of the folder for the T24 sets and for an explicit directory.  With label_set, the structures that
    label set has no labels for are left out and counted (label_filter)."""
    ts = test_sets().get(name_or_dir)
    if ts is None:
        d = Path(name_or_dir)
        if not d.is_dir():
            raise SystemExit(f"unknown test set {name_or_dir!r}; known: {sorted(test_sets())}")
        ts = TestSet(d.name, _samples_dir(d), None)
    if ts.sealed:
        if not ts.dir.is_dir():
            raise SystemExit(f"sealed test set {ts.name} not found at {ts.dir}")
        files = sorted(ts.dir.glob("*.npz"))
    else:
        names = [s.strip() for s in TEST_LIST.read_text(encoding="utf-8").splitlines() if s.strip()]
        files = [ts.dir / n for n in names]
        miss = [f for f in files if not f.exists()]
        if miss:
            raise SystemExit(f"{len(miss)} samples of {ts.name} missing, e.g. {miss[0]}")
    if label_set:
        files = label_filter(files, label_set, ts.name)
    return files[:limit] if limit else files


def spread_files(files: list[Path], k: int) -> list[Path]:
    """k structures spread over the Ng strata (mock runs: k/4 per girder count, first ones)."""
    per = max(1, k // 4)
    out = []
    for g in C.NG_VALUES:
        out += [f for f in files if f"_Ng{g}_" in f.name][:per]
    return out


def sample_ng(name: str) -> int:
    return int(Path(name).name.split("_Ng")[1][0])


def sample_index(name: str) -> int:
    return int(Path(name).stem.split("_")[1])


# ------------------------------------------------------------------------------------------ datasets / labels
def load_dataset(files: list[Path], edge: str, label_set: str = "orig", node_mode: str = "psd", arch: str = "edgegat"):
    """Evaluation dataset (see _load_dataset) with the node input of a network of node mode `node_mode`: "psd_mask"
    appends the measured flag from each sample's mask_sensor_nodes - all ones for a sample without them (every stored
    dense input: every node measured).  The module's node mode is restored afterwards.  arch "graphsage": the dataset of
    GraphSAGE_Modal_GNN (same graphs, signed targets, label set `label_set`; PSD node input only)."""
    if arch == "graphsage":
        if node_mode != "psd":
            raise ValueError(f"a GraphSAGE network has no node mode {node_mode!r}")
        import GraphSAGE_Modal_GNN as gs
        return gs.Phase1NPZDataset([Path(f) for f in files], 400, 4, edge_feature_mode=edge, shape_target_mode="signed",
                                   label_set=label_set)
    import EdgeGATConv_Modal_GNN as eg

    prev = eg.NODE_FEATURE_MODE
    eg.set_node_feature_mode(node_mode)
    try:
        return _load_dataset(files, edge, label_set)
    finally:
        eg.set_node_feature_mode(prev)


def _load_dataset(files: list[Path], edge: str, label_set: str = "orig"):
    """Evaluation dataset of `files` for a network of edge mode `edge` (T25 edge modes installed).

    label_set "orig": the stored labels (EdgeGATConv_Modal_GNN.Phase2AEdgeDataset, signed targets).
    label_set "v2": WP-A's relabelled labels.  WP-A's loader is not in the tree yet; this is the ONE place to
    adapt once it lands (label_sets.py).  Until then "v2" raises rather than silently scoring the old labels."""
    import fr_edge_modes
    import EdgeGATConv_Modal_GNN as eg

    fr_edge_modes.install_t25_modes()
    if label_set == "orig":
        return eg.Phase2AEdgeDataset([Path(f) for f in files], edge_feature_mode=edge, shape_target_mode="signed",
                                     expected_n_modes=4)
    try:
        import label_sets as LS
    except ImportError as e:  # pragma: no cover - WP-A not landed
        raise RuntimeError("label_set != 'orig' needs WP-A's label_sets.py (not present yet)") from e
    for fn in ("load_eval_dataset", "eval_dataset", "load_eval_samples", "make_dataset"):
        if hasattr(LS, fn):
            return getattr(LS, fn)([Path(f) for f in files], edge_feature_mode=edge, label_set=label_set)
    raise RuntimeError("label_sets.py has no evaluation loader under any of the names d_common.load_dataset tries")


def load_net(run_dir: Path, ckpt: str = "best_model"):
    """(model in eval mode on CPU, frequency stats, input-normalisation stats or None, checkpoint dict)."""
    import torch
    import fr_edge_modes
    import EdgeGATConv_Modal_GNN as eg
    import GraphSAGE_Modal_GNN as gs
    from infer_phase2a_unseen_structure import load_frequency_normalization
    from infer_phase2a_unseen_structure_edgegat import load_input_normalization

    fr_edge_modes.install_t25_modes()
    ck = Path(run_dir) / "checkpoints" / f"{ckpt}.pt"
    if ckpt_arch(torch.load(ck, map_location="cpu", weights_only=False)["config"]) == "graphsage":     # T25 arch jobs
        model, checkpoint = gs.load_trained_model_checkpoint(ck, device=torch.device("cpu"))
    else:
        model, checkpoint = eg.load_trained_model_checkpoint(ck, device=torch.device("cpu"))
    model.eval()
    fstats = load_frequency_normalization(checkpoint_path=ck, checkpoint=checkpoint, run_dir=Path(run_dir))
    return model, fstats, load_input_normalization(Path(run_dir)), checkpoint


# ------------------------------------------------------------------------------------------ statistics
def mac(u, v) -> float:
    u = np.asarray(u, dtype=np.float64).reshape(-1)
    v = np.asarray(v, dtype=np.float64).reshape(-1)
    return float(np.dot(u, v) ** 2 / (np.dot(u, u) * np.dot(v, v) + 1e-30))


def strat_boot(values, strata, n_boot: int = BOOT_N, seed: int = BOOT_SEED) -> tuple[float, float]:
    """95 % bootstrap interval of the mean, resampling structures with replacement WITHIN each stratum (girder count
    Ng) so every replicate keeps the test set's Ng composition.  Unit: the test structure; replicates: n_boot;
    percentile interval; fixed seed.  (Random training seeds are NOT part of this interval - see seed_table.)"""
    v = np.asarray(values, dtype=np.float64)
    s = np.asarray(strata)
    rng = np.random.default_rng(seed)
    tot = np.zeros(n_boot)
    for g in np.unique(s):
        x = v[s == g]
        tot += x[rng.integers(0, x.size, size=(n_boot, x.size))].sum(axis=1)
    m = tot / v.size
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def sd(v) -> float:
    v = np.asarray(v, float)
    return float(v.std(ddof=1)) if v.size > 1 else float("nan")


# ------------------------------------------------------------------------------------------ io
def write_csv(path: Path, rows: list[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    keys: list[str] = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    import gzip
    opener = (lambda p: gzip.open(p, "wt", newline="", encoding="utf-8")) if path.suffix == ".gz" else \
        (lambda p: open(p, "w", newline="", encoding="utf-8"))
    with opener(path) as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def read_csv_lines(path: Path) -> list[str]:
    return [s.strip() for s in Path(path).read_text(encoding="utf-8").splitlines() if s.strip()]


def read_csv(path: Path) -> list[dict]:
    path = Path(path)
    if not path.exists():
        return []
    import gzip
    opener = (lambda p: gzip.open(p, "rt", newline="", encoding="utf-8")) if path.suffix == ".gz" else \
        (lambda p: open(p, "r", newline="", encoding="utf-8"))
    with opener(path) as fh:
        return list(csv.DictReader(fh))


def write_json(path: Path, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=float), encoding="utf-8")


def num(rows: list[dict], col: str) -> np.ndarray:
    return np.array([float(r[col]) for r in rows], dtype=np.float64)


def fmt_s(seconds: float) -> str:
    return f"{seconds / 3600:.1f} h" if seconds >= 3600 else f"{seconds / 60:.1f} min"


def keep_awake() -> None:
    C.keep_awake()


def log(msg: str) -> None:
    print(msg, flush=True)
