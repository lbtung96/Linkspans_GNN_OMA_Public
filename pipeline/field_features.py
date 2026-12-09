"""Real bridge spectral features and graph inputs."""
from __future__ import annotations
from pathlib import Path
import numpy as np
import torch
from scipy.signal import get_window, welch
from fr_common import REPO
from generate_population_dataset_modes4 import PHASE1_FREQ_BINS, _compute_edge_complex_coherency_spectra
from simulate_uniform_inertial_u3_white_noise import WELCH_NFFT, WELCH_NOVERLAP, WELCH_NPERSEG, normalize_rows_by_max_abs
from phase3_utils import BANDPASS_F_HIGH, BANDPASS_F_LOW, bandpass_filter, feature_propagation, load_graph_package


N_PROP_ITER = 50


FIELD_ROOT = REPO / "data" / "legacy_preP" / "field_modal_filtering_outputs"


GRAPH_ROOT = REPO / "phase3_real_graphs"


TRAIN_GRID_SAMPLE = (REPO / "data" / "population" / "samples_phase2_bandpass"
                     / "sample_0000_Ng2_phase1_gnn.npz")


def training_freq_grid() -> np.ndarray:
    g = np.load(TRAIN_GRID_SAMPLE)["freq_bins_hz"].astype(np.float64)
    assert g.shape == (PHASE1_FREQ_BINS,), g.shape
    return g


def welch_psd_rows(sig: np.ndarray, fs: float) -> tuple[np.ndarray, np.ndarray]:
    """Row-wise Welch PSD with the synthetic pipeline's estimator settings.

    Mirrors simulate_uniform_inertial_u3_white_noise.welch_all_nodes:
    Hamming(nperseg), noverlap, nfft, detrend=False, one-sided, density.
    """
    nperseg = int(min(WELCH_NPERSEG, sig.shape[1]))
    noverlap = int(min(WELCH_NOVERLAP, nperseg // 2))
    nfft = int(WELCH_NFFT)
    window = get_window("hamming", nperseg, fftbins=True)
    f, p0 = welch(sig[0], fs=fs, window=window, nperseg=nperseg, noverlap=noverlap,
                  nfft=nfft, detrend=False, return_onesided=True, scaling="density")
    out = np.zeros((sig.shape[0], p0.size), dtype=np.float64)
    out[0] = p0
    for i in range(1, sig.shape[0]):
        _, out[i] = welch(sig[i], fs=fs, window=window, nperseg=nperseg,
                          noverlap=noverlap, nfft=nfft, detrend=False,
                          return_onesided=True, scaling="density")
    return f, out


def to_training_grid(f_native: np.ndarray, rows: np.ndarray,
                     grid: np.ndarray) -> np.ndarray:
    """Map a native-grid spectrum onto the 400-bin training grid.

    Direct truncation when the native grid already equals the training grid
    (synthetic path, fs = 200 Hz); linear interpolation otherwise (real path,
    fs = 128 Hz).  Real and imaginary parts are handled by the caller.
    """
    n = grid.size
    if f_native.size >= n and np.allclose(f_native[:n], grid, rtol=0, atol=1e-9):
        return np.ascontiguousarray(rows[:, :n])
    return np.stack([np.interp(grid, f_native, r) for r in rows], axis=0)


def propagate(x: np.ndarray, sensor_idx: np.ndarray, edge_index: np.ndarray,
              n_nodes: int) -> np.ndarray:
    """Production clamped harmonic extension (imported operator, 50 iterations)."""
    mask = torch.zeros(n_nodes, dtype=torch.bool)
    mask[sensor_idx] = True
    xt = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))
    return feature_propagation(xt, mask, torch.from_numpy(edge_index),
                               n_nodes, n_iter=N_PROP_ITER).numpy()


def corrected_node_features(
    sensor_sig: np.ndarray,
    fs: float,
    grid: np.ndarray,
    *,
    n_nodes: int,
    sensor_idx: np.ndarray,
    edge_index: np.ndarray,
    order: str = "A",
    norm_range: str = "grid",
) -> np.ndarray:
    """(n_nodes, 400) float32 node features, row-normalised by max-abs.

    order 'A': PSD -> propagate -> interpolate -> row-normalise
    order 'B': PSD -> row-normalise -> propagate -> interpolate
    norm_range 'grid': normalise over the 400 retained bins
    norm_range 'full': normalise over the full native one-sided spectrum
                       (this is what the synthetic pipeline does before it
                       truncates); only meaningful for order 'A'.
    """
    f_native, psd = welch_psd_rows(sensor_sig, fs)          # (n_sensors, n_native)

    if order == "B":
        psd = normalize_rows_by_max_abs(psd)[0]

    x = np.zeros((n_nodes, psd.shape[1]), dtype=np.float32)
    x[sensor_idx] = psd.astype(np.float32)
    prop = propagate(x, sensor_idx, edge_index, n_nodes).astype(np.float64)

    if order == "A" and norm_range == "full":
        prop = normalize_rows_by_max_abs(prop)[0]
        return to_training_grid(f_native, prop, grid).astype(np.float32)

    out = to_training_grid(f_native, prop, grid)
    if order == "A":
        out = normalize_rows_by_max_abs(out)[0]
    return out.astype(np.float32)


def corrected_edge_features(
    node_sig: np.ndarray,
    fs: float,
    grid: np.ndarray,
    edge_index: np.ndarray,
) -> np.ndarray:
    """(E_dir, 800) float32 complex-coherency edge features, interleaved [Re, Im].

    The coherency spectra come straight from the production function
    ``_compute_edge_complex_coherency_spectra``; only the mapping onto the
    training frequency grid and the interleaving are done here, matching
    ``build_cpsd_full_edge_payload``.
    """
    nperseg = int(min(WELCH_NPERSEG, node_sig.shape[1]))
    noverlap = int(min(WELCH_NOVERLAP, nperseg // 2))
    coh = _compute_edge_complex_coherency_spectra(
        edge_index=edge_index, a3_abs=node_sig, fs=fs,
        nperseg=nperseg, noverlap=noverlap, nfft=int(WELCH_NFFT),
    )                                                        # (E, nfft//2+1) complex64
    f_native = np.fft.rfftfreq(int(WELCH_NFFT), d=1.0 / fs)
    re = to_training_grid(f_native, np.real(coh).astype(np.float64), grid)
    im = to_training_grid(f_native, np.imag(coh).astype(np.float64), grid)
    out = np.zeros((coh.shape[0], 2 * grid.size), dtype=np.float32)
    out[:, 0::2] = re.astype(np.float32)
    out[:, 1::2] = im.astype(np.float32)
    return out


def build_structure(structure: str, grid: np.ndarray) -> dict:
    """Corrected real-data features for one structure."""
    field = np.load(FIELD_ROOT / structure / "data" /
                    "field_modal_filtering_outputs.npz", allow_pickle=False)
    u3 = field["raw_u3_timeseries_clean"].astype(np.float64).T     # (n_sensors, n_samples)
    fs = float(2.0 * field["freq_hz"].astype(np.float64)[-1])
    u3_bp = bandpass_filter(u3, fs, f_low=BANDPASS_F_LOW, f_high=BANDPASS_F_HIGH)

    pkg = load_graph_package(structure, graph_root=str(GRAPH_ROOT))
    sensor_idx = pkg["sensor_node_indices"].astype(int)
    edge_index = pkg["edge_index"].astype(np.int64)
    n_nodes = int(pkg["node_coords_xy_mm"].shape[0])
    assert sensor_idx.size == u3.shape[0], (
        f"{structure}: {sensor_idx.size} sensor nodes vs {u3.shape[0]} channels")

    # node features, both orderings
    x_a = corrected_node_features(u3_bp, fs, grid, n_nodes=n_nodes,
                                  sensor_idx=sensor_idx, edge_index=edge_index,
                                  order="A", norm_range="grid")
    x_b = corrected_node_features(u3_bp, fs, grid, n_nodes=n_nodes,
                                  sensor_idx=sensor_idx, edge_index=edge_index,
                                  order="B")
    # third variant: order A but normalised over the full native spectrum, which
    # is literally what the synthetic pipeline does before truncating.  On the
    # real path the subsequent resample onto the coarser training grid means the
    # retained row max lands slightly below 1.0.
    x_a_full = corrected_node_features(u3_bp, fs, grid, n_nodes=n_nodes,
                                       sensor_idx=sensor_idx, edge_index=edge_index,
                                       order="A", norm_range="full")

    # edge features: propagate the bandpassed time series, then coherency
    ts = np.zeros((n_nodes, u3_bp.shape[1]), dtype=np.float32)
    ts[sensor_idx] = u3_bp.astype(np.float32)
    ts_prop = propagate(ts, sensor_idx, edge_index, n_nodes).astype(np.float64)
    ea = corrected_edge_features(ts_prop, fs, grid, edge_index)

    # labels and geometry are carried over unchanged from the production dataset
    ds = np.load(GRAPH_ROOT / structure / "phase3_dataset.npz", allow_pickle=False)
    out = {k: ds[k] for k in ds.files}
    out["x_psd"] = x_a
    out["x_psd_order_B"] = x_b
    out["x_psd_norm_full"] = x_a_full
    out["edge_attr_cpsd_full"] = ea
    out["freq_hz_grid"] = grid.astype(np.float32)
    out["fs_hz"] = np.float64(fs)
    out["n_samples"] = np.int64(u3.shape[1])
    assert out["edge_attr_cpsd_full"].shape[0] == edge_index.shape[1]
    assert np.array_equal(out["edge_index"], edge_index)
    return out
