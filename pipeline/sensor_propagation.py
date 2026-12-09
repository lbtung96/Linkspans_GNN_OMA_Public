"""Sparse sensor placement and clamped feature propagation."""
from __future__ import annotations
import numpy as np
import torch
from scipy.signal import get_window
from phase3_utils import feature_propagation
from generate_population_dataset_modes4 import PHASE1_FREQ_BINS, build_cpsd_full_edge_payload
from simulate_uniform_inertial_u3_white_noise import WELCH_NFFT, WELCH_NPERSEG, WELCH_NOVERLAP, normalize_rows_by_max_abs, welch_all_nodes


N_PROP_ITER = 50


CORNER_TOL_MM = 1.0


def propagate(x: np.ndarray, known_idx: np.ndarray, edge_index: np.ndarray,
              n_nodes: int) -> np.ndarray:
    """Production clamped harmonic extension (phase3_utils.feature_propagation)."""
    mask = torch.zeros(n_nodes, dtype=torch.bool)
    mask[known_idx] = True
    xt = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))
    return feature_propagation(xt, mask, torch.from_numpy(edge_index),
                               n_nodes, n_iter=N_PROP_ITER).numpy()


def node_psd_features(sig: np.ndarray, fs: float) -> np.ndarray:
    """(n, 400) row-normalised Welch PSD, the synthetic pipeline's convention."""
    window = get_window("hamming", WELCH_NPERSEG, fftbins=True)
    _, paa = welch_all_nodes(sig, fs, window, nperseg=WELCH_NPERSEG,
                             noverlap=WELCH_NOVERLAP, nfft=WELCH_NFFT)
    return normalize_rows_by_max_abs(paa)[0][:, :PHASE1_FREQ_BINS]


def edge_features(edge_index: np.ndarray, sig: np.ndarray, fs: float,
                  freq_bins: np.ndarray) -> np.ndarray:
    return build_cpsd_full_edge_payload(
        edge_index=edge_index, freq_bins_hz=freq_bins, a3_abs=sig, fs=fs,
        nperseg=WELCH_NPERSEG, noverlap=WELCH_NOVERLAP, nfft=WELCH_NFFT,
    )["edge_attr_cpsd_full"]


def girder_ys(sampled: dict, family: str) -> list[float]:
    ng, dy = int(sampled["Ng"]), float(sampled["dy_mm"])
    js = [0, ng - 1] if family == "outer" else list(range(ng))
    return [j * dy for j in js]


def station_nodes(coords_xy: np.ndarray, sampled: dict, n: int, family: str) -> np.ndarray:
    """Nodes at x = L(1 - k/n), k = 0..n-1, on each selected girder line."""
    L = float(sampled["L_mm"])
    out = []
    for y in girder_ys(sampled, family):
        on = np.where((np.abs(coords_xy[:, 1] - y) < CORNER_TOL_MM)
                      & (coords_xy[:, 0] > 0.0) & (coords_xy[:, 0] <= L + CORNER_TOL_MM))[0]
        for k in range(n):
            x_target = L * (1.0 - k / n)
            dist = np.round(np.abs(coords_xy[on, 0] - x_target) / L, 6)
            order = np.lexsort((coords_xy[on, 0], dist))
            out.append(int(on[order[0]]))
    out = np.asarray(out, dtype=np.int64)
    if np.unique(out).size != out.size:
        raise ValueError(f"n = {n}: two stations snapped to the same node")
    return out


def propagated_inputs(a3: np.ndarray, fs: float, sensors: np.ndarray,
                      edge_index: np.ndarray, freq_bins: np.ndarray) -> tuple:
    """Propagated inputs for any sensor set."""
    n = a3.shape[0]
    a3_s = a3[sensors]
    window = get_window("hamming", WELCH_NPERSEG, fftbins=True)
    _, psd_s = welch_all_nodes(a3_s, fs, window, nperseg=WELCH_NPERSEG,
                               noverlap=WELCH_NOVERLAP, nfft=WELCH_NFFT)
    xp = np.zeros((n, psd_s.shape[1]), dtype=np.float32)
    xp[sensors] = psd_s
    psd_prop = propagate(xp, sensors, edge_index, n).astype(np.float64)
    x = normalize_rows_by_max_abs(psd_prop)[0][:, :PHASE1_FREQ_BINS]

    xt = np.zeros((n, a3_s.shape[1]), dtype=np.float32)
    xt[sensors] = a3_s
    ts_prop = propagate(xt, sensors, edge_index, n).astype(np.float64)
    ea = edge_features(edge_index, ts_prop, fs, freq_bins)
    rms = np.sqrt(np.mean(ts_prop ** 2, axis=1))
    return x, ea, float(rms.min() / rms[sensors].mean()), int(np.sum(rms == 0.0))
