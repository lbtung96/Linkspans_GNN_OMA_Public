"""Plain spectral mode identification and geometric mode labelling."""
from __future__ import annotations
import numpy as np
from scipy.signal import find_peaks, get_window
from simulate_uniform_inertial_u3_white_noise import WELCH_NFFT, WELCH_NPERSEG, WELCH_NOVERLAP
from generate_population_dataset_modes4 import _parse_params_json
import fr_common as C
import k_common as K
import v_common as V
import y_common as Y
import simulate_uniform_inertial_u3_white_noise as SIM
from pathlib import Path
F_MAX_HZ = 20.0
X_TOL_FRAC = 0.02
THETAS = (0.05, 0.1, 0.2, 0.3, 0.5, 0.8)
RES = Y.T22_RESULTS


TOL_MM = 1.0


CLASSES = ("bend1", "tors1", "bend2", "tors2")


def line_correlation(values: np.ndarray, coords: np.ndarray, ya: float, yb: float, x_tol: float) -> float:
    """Uncentred correlation between two girder lines, nodes paired by x: > 0 in phase."""
    a = np.where(np.abs(coords[:, 1] - ya) < TOL_MM)[0]
    b = np.where(np.abs(coords[:, 1] - yb) < TOL_MM)[0]
    pa, pb = [], []
    for i in a:
        j = b[np.argmin(np.abs(coords[b, 0] - coords[i, 0]))]
        if abs(coords[j, 0] - coords[i, 0]) <= x_tol:
            pa.append(values[i]); pb.append(values[j])
    pa, pb = np.asarray(pa), np.asarray(pb)
    return float(pa @ pb / np.sqrt((pa @ pa) * (pb @ pb) + 1e-300))


def classes(shapes: np.ndarray, freqs: np.ndarray, coords: np.ndarray, ya: float, yb: float,
            x_tol: float) -> list[str]:
    """Class of each target mode (columns of shapes): character, then rank by frequency."""
    kind = ["bend" if line_correlation(shapes[:, m], coords, ya, yb, x_tol) >= 0 else "tors"
            for m in range(shapes.shape[1])]
    out = [""] * shapes.shape[1]
    for k in ("bend", "tors"):
        ms = sorted([m for m in range(shapes.shape[1]) if kind[m] == k], key=lambda m: freqs[m])
        for r, m in enumerate(ms):
            out[m] = f"{k}{min(r + 1, 2)}"
    return out


BAND_HZ = (1.5, 20.0)


MAX_PEAKS = 25


def fdd(G: np.ndarray, f: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Band-limited bins, s1 and the leading eigenvector at each bin."""
    keep = np.where((f >= BAND_HZ[0]) & (f <= BAND_HZ[1]))[0]
    Gb = np.moveaxis(G[:, :, keep], -1, 0)                        # (F, s, s), Hermitian
    w, v = np.linalg.eigh(Gb)
    return keep, w[:, -1], v[:, :, -1]


def peaks(G: np.ndarray, f: np.ndarray, prominence: float) -> list[dict]:
    keep, s1, U = fdd(G, f)
    idx, props = find_peaks(np.log10(np.maximum(s1, 1e-300)), prominence=prominence)
    idx = np.sort(idx[np.argsort(-props["prominences"])[:MAX_PEAKS]])
    out = []
    for i in idx:
        u = U[i]
        u = u * np.conj(u[np.argmax(np.abs(u))]) / np.abs(u[np.argmax(np.abs(u))])   # largest entry real > 0
        out.append({"bin": int(keep[i]), "f": float(f[keep[i]]), "s1": float(s1[i]), "u": u / np.linalg.norm(u)})
    return out


def character(u: np.ndarray, sxy: np.ndarray, ya: float, yb: float, x_tol: float, tol: float = 1.0) -> str:
    """'bend' if the kept sensors on the two outer girders move in phase, else 'tors'."""
    a = np.where(np.abs(sxy[:, 1] - ya) < tol)[0]
    b = np.where(np.abs(sxy[:, 1] - yb) < tol)[0]
    acc = 0.0
    for i in a:
        j = b[np.argmin(np.abs(sxy[b, 0] - sxy[i, 0]))]
        if abs(sxy[j, 0] - sxy[i, 0]) <= x_tol:
            acc += float(np.real(u[i] * np.conj(u[j])))
    return "bend" if acc >= 0 else "tors"


def assign_rank(pk: list[dict], chars: list[str]) -> dict[str, int]:
    out = {}
    for k in ("bend", "tors"):
        ids = sorted([i for i, c in enumerate(chars) if c == k], key=lambda i: pk[i]["f"])
        for r, i in enumerate(ids[:2]):
            out[f"{k}{r + 1}"] = i
    return out


def mac_c(u, v) -> float:
    return float(np.abs(np.vdot(u, v)) ** 2 / (np.vdot(u, u).real * np.vdot(v, v).real + 1e-300))


def segment_spectra(a: np.ndarray, fs: float) -> np.ndarray:
    """X (n, nseg, F), scaled so that the Welch CSD is mean_g conj(X_i) X_j."""
    win = get_window("hamming", WELCH_NPERSEG, fftbins=True)
    step = WELCH_NPERSEG - WELCH_NOVERLAP
    nseg = (a.shape[1] - WELCH_NPERSEG) // step + 1
    idx = np.arange(nseg)[:, None] * step + np.arange(WELCH_NPERSEG)[None, :]
    X = np.fft.rfft(a[:, idx] * win, n=WELCH_NFFT, axis=-1)
    w = np.full(X.shape[-1], 2.0)
    w[0] = 1.0
    w[-1] = 1.0
    return X * np.sqrt(w / (fs * (win ** 2).sum()))


SET_DIRS = {"paper_varexc": K.T11_TEST, "paper_varexc_T120": K.sdir("paper_varexc_T120")}


WHITE_T = {"paper_varexc": 60.0, "paper_varexc_T120": 120.0}


SUBSET_SEED = 20261225


def set_dir(ts: str) -> Path:
    return SET_DIRS[ts] if ts in SET_DIRS else Y.sdir(ts)


def spec_for(ts: str, idx: int) -> dict:
    """y_common's record spec; the two white sets are test_T30's white record at their own length."""
    if ts in WHITE_T:
        s = Y.record_spec("test_T30", idx)
        s["t_total"] = WHITE_T[ts]
        s["set"] = ts
        return s
    return Y.record_spec(ts, idx)


def names(n: int | None) -> list[str]:
    allf = K.read_list(K.TEST_LIST)
    if n is None or n >= len(allf):
        return allf
    pick = np.sort(np.random.default_rng(SUBSET_SEED).choice(len(allf), size=int(n), replace=False))
    return [allf[i] for i in pick]
