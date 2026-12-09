"""T25 mask arm (EC-30 / EC-41) - shared constants, the layout menu and the masked-input builder.

The mask arm trains the main network's job on inputs that look like the sparse-measurement analysis'
(analysis 3) inputs: only a sensor layout's nodes keep their own response, every other node is filled by
the production propagation operator.  Design: results/T25_downstream/mask_arm/DESIGN.md.

Records.  Every structure keeps its ONE own record, SeedSequence([20261125, idx]) - the record of
data/T13/trainval_N2000, i.e. the main (dense) network's training input.  The K record pools of
records.py hold K sensor LAYOUTS of that same record, so the arm differs from the main network only by
the masking (not by extra excitation records).

Layouts (analysis 3 / E14 stage 3, `stage3_sensor_sweep.station_nodes`, imported unchanged): n stations per
girder line at x = L(1 - k/n), k = 0..n-1, snapped to nodes; front beam always measured, hinge line never;
family `outer` (the two outermost girders, 2n sensors) or `all` (every girder, Ng*n sensors), n in LEVELS.
Sparse only (user decision 2026-11-26): no `dense` entry - the dense end of the comparison is the main / sweep
network's, so EC-30's contrast is dense-trained vs mask-trained.  (DENSE_IN_MENU = True restores the earlier menu.)

Assignment.  For structure idx the menu is MENU_ORDER resolved to sensor sets, with layouts that resolve
to the same node set as an earlier entry (Ng = 2: outer == all, so 9 entries; 18 otherwise) or that cannot be
built (two stations on one node) dropped; then

    pick = np.random.default_rng(np.random.SeedSequence([MASK_LAYOUT_BASE, idx])).choice(len(menu), K, replace=False)

and pool k holds layout menu[pick[k]].  Pool 0 also serves as the validation input (fr_train builds the
validation set once, from pools[0]; only the training set is a records.VariantSet), so the validation input is one
fixed masked draw per structure, the same in every epoch and for every seed.  Every structure of the N = 2000 union is written to every pool, whatever its train/val role.

Masked inputs: E14 stage 2 `propagated_inputs` (E5 order 'A'), line for line, extended to also return the
row scale and the two matched-frequency CPSD arrays, so every excitation-dependent key of the sample is
consistent with the layout (h_common.EXC_KEYS).  d_mask_prepare checks it equals E14's function exactly.
Orientation (edge_attr_geom) is copied, never propagated.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import h_common as H  # noqa: E402  (ec_common, fr_common, resimulate_payload, EXC_KEYS)

EC, C, REPO = H.EC, H.C, H.REPO

# ---------------------------------------------------------------- registry
MASK_LAYOUT_BASE = 20261320          # seed registry (DATA.md): layout draw per structure, [base, idx]
REC_BASE = H.TRAIN_EXC_BASE          # 20261125: the structures' own record (T13 trainval_N2000)
K = 4                                # pools = layouts per structure (memory: as T17's four record pools)
LEVELS = (1, 2, 3, 4, 5, 6, 8, 10, 12)
FAMILIES = ("outer", "all")
DENSE_IN_MENU = False                # sparse layouts only (2026-11-26); True = `dense` as one more menu entry
MENU_ORDER = (("dense", "dense", 0),) + tuple((f"{fam}_n{n:02d}", fam, n) for fam in FAMILIES for n in LEVELS)
if not DENSE_IN_MENU:
    MENU_ORDER = MENU_ORDER[1:]

SRC_DIR = EC.EC_DATA / "T13" / "trainval_N2000" / "samples"     # read only (hard links)
DATA_ROOT = EC.EC_DATA / "T25_mask"
PILOT_ROOT = EC.EC_DATA / "T25_mask_pilot"
RESULTS = EC.EC_RESULTS / "T25_downstream" / "mask_arm"
SPLIT_LISTS = (C.SPLITS / "N2000_train.txt", C.SPLITS / "N2000_val.txt")
SPLIT_LISTS_V2 = (EC.EC_DATA / "splits_v2" / "N2000_train.txt", EC.EC_DATA / "splits_v2" / "N2000_val.txt")

MASK_KEYS = ("mask_layout", "mask_family", "mask_n_per_line", "mask_sensor_nodes", "mask_pool")

T28_LAYOUT_BASE = 20261430
T28_DATA_ROOT = EC.EC_DATA / "T28_mask_outer"
T28_PILOT_ROOT = EC.EC_DATA / "T28_mask_outer_pilot"
T28_RESULTS = EC.EC_RESULTS / "T28_outer_budget" / "mask_arm"
T28_MENU_ORDER = tuple((f"outer_n{n:02d}", "outer", n) for n in range(1, 9))


def pool_dir(root: Path, k: int) -> Path:
    return Path(root) / f"pool{k}" / "samples"


def pool_dirs(root: Path = DATA_ROOT) -> list[Path]:
    """The K folders to pass as fr_train.train(pools=...); pools[0] also holds the validation inputs."""
    return [pool_dir(root, k) for k in range(K)]


def structures() -> list[str]:
    """The N = 2000 union (train + val), in index order; data/splits_v2 must hold the same union if present."""
    names = sorted(set(H.read_list(SPLIT_LISTS[0])) | set(H.read_list(SPLIT_LISTS[1])), key=H.sample_index)
    if all(p.exists() for p in SPLIT_LISTS_V2):
        v2 = set(H.read_list(SPLIT_LISTS_V2[0])) | set(H.read_list(SPLIT_LISTS_V2[1]))
        if v2 != set(names):
            raise RuntimeError("data/splits_v2 N2000 union differs from data/splits N2000 union")
    return names


# ---------------------------------------------------------------- layouts
def _e14():
    import sensor_propagation as S
    return S, S


def layout_menu(coords_xy: np.ndarray, sampled: dict, menu_name: str = "t25") -> tuple[list[dict], list[dict]]:
    """Menu entries {label, family, n, sensors} in MENU_ORDER, duplicates and failures removed (returned apart)."""
    _, S3 = _e14()
    n_nodes = coords_xy.shape[0]
    menu, dropped, seen = [], [], {}
    for label, fam, n in (MENU_ORDER if menu_name == "t25" else T28_MENU_ORDER):
        if fam == "dense":
            s = np.arange(n_nodes, dtype=np.int64)
        else:
            try:
                s = S3.station_nodes(coords_xy, sampled, n, fam)
            except ValueError as e:
                dropped.append({"label": label, "reason": f"unbuildable: {e}"})
                continue
        key = tuple(sorted(int(i) for i in s))
        if key in seen:
            dropped.append({"label": label, "reason": f"same nodes as {seen[key]}"})
            continue
        seen[key] = label
        menu.append({"label": label, "family": fam, "n": int(n), "sensors": np.asarray(s, dtype=np.int64)})
    return menu, dropped


def draw_layouts(idx: int, menu: list[dict], menu_name: str = "t25") -> list[dict]:
    """Pool k's layout for structure idx: K distinct menu entries, deterministic from [MASK_LAYOUT_BASE, idx]."""
    if len(menu) < K:
        raise RuntimeError(f"structure {idx}: menu has {len(menu)} < K = {K} layouts")
    base = MASK_LAYOUT_BASE if menu_name == "t25" else T28_LAYOUT_BASE
    rng = np.random.default_rng(np.random.SeedSequence([base, int(idx)]))
    pick = rng.choice(len(menu), size=K, replace=False)
    return [menu[int(i)] for i in pick]


# ---------------------------------------------------------------- masked inputs
def masked_features(a3: np.ndarray, fs: float, sensors: np.ndarray, edge_index: np.ndarray,
                    freq_bins: np.ndarray, matched_freq_hz: np.ndarray) -> tuple[dict, dict]:
    """E14 stage 2 `propagated_inputs`, same operations in the same order, plus x_psd_row_scale and the
    8-d CPSD arrays of the propagated time series.  Returns (features keyed as h_common.EXC_KEYS, diag)."""
    import generate_population_dataset_modes4 as gen
    from scipy.signal import get_window
    from simulate_uniform_inertial_u3_white_noise import (WELCH_NFFT, WELCH_NOVERLAP, WELCH_NPERSEG,
                                                          normalize_rows_by_max_abs, welch_all_nodes)
    S2, _ = _e14()
    n = a3.shape[0]
    a3_s = a3[sensors]
    window = get_window("hamming", WELCH_NPERSEG, fftbins=True)
    _, psd_s = welch_all_nodes(a3_s, fs, window, nperseg=WELCH_NPERSEG, noverlap=WELCH_NOVERLAP, nfft=WELCH_NFFT)
    xp = np.zeros((n, psd_s.shape[1]), dtype=np.float32)
    xp[sensors] = psd_s
    psd_prop = S2.propagate(xp, sensors, edge_index, n).astype(np.float64)
    x_norm, row_scale = normalize_rows_by_max_abs(psd_prop)
    x = x_norm[:, : gen.PHASE1_FREQ_BINS]

    xt = np.zeros((n, a3_s.shape[1]), dtype=np.float32)
    xt[sensors] = a3_s
    ts_prop = S2.propagate(xt, sensors, edge_index, n).astype(np.float64)
    ea = S2.edge_features(edge_index, ts_prop, fs, freq_bins)
    kw = dict(edge_index=edge_index, freq_bins_hz=freq_bins, a3_abs=ts_prop, fs=fs, nperseg=WELCH_NPERSEG,
              noverlap=WELCH_NOVERLAP, nfft=WELCH_NFFT)
    cpsd = gen.build_cpsd_edge_payload(matched_freq_hz=np.asarray(matched_freq_hz, dtype=float), **kw)
    rms = np.sqrt(np.mean(ts_prop ** 2, axis=1))
    feats = {
        "x_psd": np.asarray(x, dtype=float),
        "x_psd_row_scale": np.asarray(row_scale, dtype=float),
        "edge_attr_cpsd": np.asarray(cpsd["edge_attr_cpsd"], dtype=np.float32),
        "edge_attr_cpsd_resonance": np.asarray(cpsd["edge_attr_cpsd_resonance"], dtype=np.float32),
        "edge_attr_cpsd_full": np.asarray(ea, dtype=np.float32),
    }
    diag = {"reach_rms_min_over_sensor_mean": float(rms.min() / rms[sensors].mean()),
            "unreached_nodes": int(np.sum(rms == 0.0))}
    return feats, diag
