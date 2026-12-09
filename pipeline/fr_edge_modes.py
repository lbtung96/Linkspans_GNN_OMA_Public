"""Edge-feature modes - library code since the 2026-11-24 restructure; this module is kept for its callers.

In the archive, this module patched four modes into the imported library modules in memory
(2026-09-28/29): GraphSAGE "cpsd_full" (800-d coherency) and "geom_orient"; EdgeGAT "geom_orient" and
"zero".  EC T16 then patched in EdgeGAT's 802-d "cpsd_full_orient" (p_common.install_cohorient).  All
five are now ordinary modes of GraphSAGE_Modal_GNN / EdgeGATConv_Modal_GNN, with the same arithmetic:

  geom_orient        (cos theta, sin theta) of the stored edge angle edge_attr_geom[:, 1], float32
  zero (EdgeGAT)     zeros of shape (E, 2): every edge gets the same learned embedding
  cpsd_full (GS)     edge_attr_cpsd_full, 800-d, mapped by GraphSAGE's encoder to one positive weight
  cpsd_full_orient   hstack(edge_attr_cpsd_full, orientation), 802-d, float32

install() is now a check that the library carries them; orientation() is the library's
edge_orientation().
"""

from __future__ import annotations

import numpy as np

GS_CPSD_FULL = "cpsd_full"
GS_GEOM_ORIENT = "geom_orient"
EG_GEOM_ORIENT = "geom_orient"
EG_ZERO = "zero"
CPSD_FULL_DIM = 800
ORIENT_DIM = 2


def orientation(data) -> np.ndarray:
    """(cos theta, sin theta) per directed edge, float32, from the stored edge angle."""
    import GraphSAGE_Modal_GNN as gs
    return gs.edge_orientation(data)


def install() -> None:
    """No patching: assert the library carries every mode this module used to add."""
    import EdgeGATConv_Modal_GNN as eg
    import GraphSAGE_Modal_GNN as gs

    missing = [m for m in (GS_CPSD_FULL, GS_GEOM_ORIENT) if m not in gs.EDGE_FEATURE_MODES]
    missing += [m for m in (EG_GEOM_ORIENT, EG_ZERO, "cpsd_full_orient") if m not in eg.EDGE_FEATURE_MODES]
    if missing:
        raise RuntimeError(f"library edge modes missing: {missing}")


# ---------------------------------------------------------------------------------------------------
# T25 (2026-11-26), additive: the EC-04 edge-input ablation modes and a generic edge builder.
#
# The 800-d coherency is interleaved [Re_0, Im_0, Re_1, Im_1, ...] over the 400 training bins (checked
# against generate_population_dataset_modes4.build_cpsd_full_edge_payload: [:, 0::2] = real, [:, 1::2] =
# imaginary).  Modes (all EdgeGAT-only, none stored in a sample file; computed from edge_attr_cpsd_full):
#
#   cpsd_real_orient   real part of the coherency (400-d, the Re columns) + orientation (cos, sin)   402-d
#   cpsd_mag_orient    magnitude |gamma| = sqrt(Re^2 + Im^2) per bin (400-d)         + orientation   402-d
#
# together with the library's cpsd_full_orient (802-d) and geom_orient (2-d) they are the four EC-04 arms.
# The library modules are not edited: install_t25_modes() adds the two names to
# EdgeGATConv_Modal_GNN.EDGE_FEATURE_MODES and wraps its _resolve_edge_attr_array (a module-global that the
# dataset classes look up at call time), in memory, in the process that trains or scores such a network.
# Every other mode goes through the original function untouched, so archived results are unaffected.
# ---------------------------------------------------------------------------------------------------
T25_REAL_ORIENT = "cpsd_real_orient"
T25_MAG_ORIENT = "cpsd_mag_orient"
T25_MODES = (T25_REAL_ORIENT, T25_MAG_ORIENT)
EDGE_DIM = {"cpsd_full": 800, "cpsd_full_orient": 802, "geom_orient": 2, "zero": 2,
            T25_REAL_ORIENT: 402, T25_MAG_ORIENT: 402}


def coherency_real(coh800: np.ndarray) -> np.ndarray:
    """(E, 400) real part of the interleaved 800-d complex coherency."""
    return np.ascontiguousarray(np.asarray(coh800)[:, 0::2], dtype=np.float32)


def coherency_magnitude(coh800: np.ndarray) -> np.ndarray:
    """(E, 400) magnitude of the interleaved 800-d complex coherency (float32)."""
    c = np.asarray(coh800, dtype=np.float64)
    return np.sqrt(c[:, 0::2] ** 2 + c[:, 1::2] ** 2).astype(np.float32)


def edge_input(mode: str, coh800: np.ndarray, orient: np.ndarray) -> np.ndarray:
    """The edge-feature array of `mode` from the 800-d coherency and the 2-d orientation (float32).
    Used wherever inputs are built outside a sample file (sparse measurement, real bridges, fine-tuning)."""
    if mode == "cpsd_full":
        return np.asarray(coh800, np.float32)
    if mode == "geom_orient":
        return np.asarray(orient, np.float32)
    if mode == "zero":
        return np.zeros((np.asarray(orient).shape[0], 2), np.float32)
    if mode == "cpsd_full_orient":
        return np.hstack([coh800, orient]).astype(np.float32)
    if mode == T25_REAL_ORIENT:
        return np.hstack([coherency_real(coh800), orient]).astype(np.float32)
    if mode == T25_MAG_ORIENT:
        return np.hstack([coherency_magnitude(coh800), orient]).astype(np.float32)
    if mode == T26_REAL:                                       # T26 (additive): = the T25 arrays' first 400 columns
        return coherency_real(coh800)
    if mode == T26_MAG:
        return coherency_magnitude(coh800)
    raise ValueError(f"unknown edge mode {mode!r}")


# ---------------------------------------------------------------------------------------------------
# T26 (2026-12-01), additive: the real part and the magnitude WITHOUT the orientation (400-d each), library modes
# of both architectures (GraphSAGE_Modal_GNN.T26_EDGE_FEATURE_MODES, EdgeGATConv_Modal_GNN.T26_EDGE_FEATURE_MODES;
# GraphSAGE also gained cpsd_real_orient / cpsd_mag_orient).  Same arithmetic as the T25 modes above minus the two
# orientation columns; edge_input() builds them for in-memory inputs.  Nothing above changes.
# ---------------------------------------------------------------------------------------------------
T26_REAL = "cpsd_real"
T26_MAG = "cpsd_mag"
T26_MODES = (T26_REAL, T26_MAG)
EDGE_DIM.update({T26_REAL: 400, T26_MAG: 400})


def install_t25_modes() -> None:
    """Make the T25 modes known to EdgeGATConv_Modal_GNN (idempotent, in memory only)."""
    import EdgeGATConv_Modal_GNN as eg

    if getattr(eg, "_t25_modes_installed", False):
        return
    orig = eg._resolve_edge_attr_array

    def resolve(data, edge_feature_mode):
        if edge_feature_mode in T25_MODES:
            coh = np.asarray(data["edge_attr_cpsd_full"], dtype=np.float32)
            return edge_input(edge_feature_mode, coh, orientation(data))
        return orig(data, edge_feature_mode)

    eg._resolve_edge_attr_array = resolve
    eg.EDGE_FEATURE_MODES = tuple(eg.EDGE_FEATURE_MODES) + tuple(m for m in T25_MODES if m not in eg.EDGE_FEATURE_MODES)
    eg._t25_modes_installed = True
