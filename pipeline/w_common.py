"""T21 - GraphSAGE screen under the new protocol: does the layer matter once the data and the loss are fixed?

Every w_*.py script imports this.  Run from the repository root through tools/run_stage.py.

T16 trained EdgeGAT on T13's own-record data with the sign-invariant loss (N = 600, 400 epochs, seed 123).
T21 copies that design exactly and changes only the layer: GraphSAGE (GraphSAGE_Modal_GNN.ModalGNN, the
paper's ablation architecture: an edge MLP maps each edge vector to one scalar, sigmoid, EdgeWeightNorm("both"),
and the weights scale SAGEConv "pool" messages).

Same as T16: the 508 N600 training structures, four own records each (T13's pools, one drawn per epoch with
records.EPOCH_SEED = 20261130, so the draws are T16's), the 92 N600 validation structures under record r0,
400 epochs, seed 123, batch 16, Adam 1e-3, frequency weight 0.25, sign-invariant shape loss, best-validation
checkpoint on the total validation loss, 2 torch threads.  No new simulation and no new seed base.

  arm                              edges                       dim   T16's EdgeGAT counterpart
  ec_t21_sage_none_signinv         none (zeros)                2     ec_t16_none_signinv
  ec_t21_sage_orient_signinv       orientation (cos, sin)      2     ec_t16_orient_signinv
  ec_t21_sage_coh_signinv          coherency                   800   ec_t16_coh_signinv
  ec_t21_sage_cohorient_signinv    coherency + orientation     802   ec_t16_cohorient_signinv

What changed in the library for this (all additive; every archived result still reproduces, see train_checks):
fr_train lets the GraphSAGE branch use record pools (records.py) and the sign-invariant loss;
GraphSAGE_Modal_GNN has the 802-d "cpsd_full_orient" edge mode; s5_zeroshot.evaluate takes a checkpoint loader.
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import p_common as P  # noqa: E402

K, H, EC, C = P.K, P.H, P.EC, P.C
T21_RESULTS = EC.EC_RESULTS / "T21_graphsage_screen"
T21_LOGS = EC.EC / "logs"
T21_GATES = EC.EC_RUNS / "ec_t21_gates"
T16_RESULTS = P.T16_RESULTS
EPOCHS = 400
SEED = 123
POOLS = P.POOLS_K4                      # T16's pools: T11 trainval (r0, also validation), T13 rec1..rec3
COH_ORIENT = P.COH_ORIENT

# arm -> its edge mode, its EdgeGAT twin in T16
ARMS = {
    "ec_t21_sage_none_signinv": {"edge": "zero", "twin": "ec_t16_none_signinv", "key": "none",
                                 "label": "GraphSAGE, no edges"},
    "ec_t21_sage_orient_signinv": {"edge": "geom_orient", "twin": "ec_t16_orient_signinv", "key": "orient",
                                   "label": "GraphSAGE, orientation"},
    "ec_t21_sage_coh_signinv": {"edge": "cpsd_full", "twin": "ec_t16_coh_signinv", "key": "coh",
                                "label": "GraphSAGE, coherency"},
    "ec_t21_sage_cohorient_signinv": {"edge": COH_ORIENT, "twin": "ec_t16_cohorient_signinv", "key": "cohorient",
                                      "label": "GraphSAGE, coherency + orientation"},
}
for _a in ARMS.values():
    _a.update(arch="graphsage", loss="signinv", amp=False)
# T16 arms re-used as comparison and as the scoring gate (never retrained here)
EDGEGAT = {n: {**P.ARMS[n], "arch": "edgegat"} for n in (a["twin"] for a in ARMS.values())}
ALL = {**ARMS, **EDGEGAT}
GATE_REFS = ("ec_t16_orient_signinv", "ec_t16_cohorient_signinv")   # re-scored by the T21 path (gate e)

# paired contrasts: (a, b, label)
CONTRASTS = (
    [(n, a["twin"], f"{a['key']}: GraphSAGE minus EdgeGAT") for n, a in ARMS.items()]
    + [("ec_t21_sage_coh_signinv", "ec_t21_sage_orient_signinv", "GraphSAGE: coherency minus orientation"),
       ("ec_t21_sage_cohorient_signinv", "ec_t21_sage_orient_signinv",
        "GraphSAGE: coherency+orientation minus orientation"),
       ("ec_t21_sage_orient_signinv", "ec_t21_sage_none_signinv", "GraphSAGE: orientation minus no edges")])


def note(name: str) -> str:
    a = ARMS[name]
    return (f"T21 GraphSAGE screen (400 epochs): {a['label']}; edges {a['edge']}, sign-invariant loss; "
            f"4 own records per training structure (T13 pools, as T16), validation pool 0")
