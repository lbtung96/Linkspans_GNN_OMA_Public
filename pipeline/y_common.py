"""T22 - excitation study: what the simulated excitation must contain for the network to transfer.

Every y_*.py script imports this.  Run from the repository root through tools/run_stage.py.

T22 keeps the paper's support excitation (independent white base acceleration at every support DOF, a record per
structure) and transforms it, one option at a time, on the N = 600 split:

  colour alpha   each support input's PSD is shaped to f^-alpha (frequency domain, gain max(f, 1.5 Hz)^(-alpha/2): flat
                 below the 1.5 Hz of the training bandpass, which removes it anyway), then rescaled to the RMS of
                 the white row it came from
  narrowband     input = sqrt(1 - p) x (the white or coloured input) + sqrt(p) x narrowband; the narrowband part is
                 white noise through a 2nd-order resonance (damping 0.02) centred at fc ~ U[2, 15] Hz, drawn once per
                 record, an independent noise per support DOF, RMS-matched before mixing
  correlation    per DOF direction, x_i = sqrt(rho) c + sqrt(1 - rho) e_i; e_i is the support's own input after the two
                 options above, c one common signal per direction (3 rows) built the same way from a stream of its own
                 (so every support keeps the same spectrum); each final row is rescaled to the RMS of its white row
  noise          T20's measurement-noise floor, now for supports: white noise at every graph node before the 1.5-20 Hz
                 bandpass, sigma = ALPHA x the in-band RMS of the deck-node response.  ALPHA_s = 0.2, recorded by
                 y_fit_noise.py --alpha 0.2 (manual: peak-to-background cannot be matched for support excitation, 16.65 at
                 ALPHA 0 < the field's 23.45; 0.2 matches the field's background coherency, 0.477, and is within 0.02 of
                 its coherency at the modes, 0.941; noise_fit_scan.csv).  The test noise sets use absolute levels
                 0.2 / 0.5 / 1.0 (field-like, 2.5x, 5x)
  record length  the simulator's t_total

With every option off nothing is touched: v_common.simulate(S, 'supports', seed) is the library simulator's record.

Seeds (a variant of an existing record keeps that set's base for the underlying white record; every ADDED random
component has a base of its own; record i of a stream = SeedSequence([base, structure index])):
  white records     training 20261125 (T11 / T13 r0), test 20261126 (T11 paper_varexc)
  training side     20261200 noise_trainval noise | 20261201 mixed_trainval draws (alpha, rho, narrowband on/off) |
                    20261202 mixed_trainval common signal c | 20261203 mixed_trainval narrowband (centre, then noise) |
                    20261209 ALPHA_s fit noise ([base, bridge])
  test side         20261290 / 91 / 92 noise at ALPHA 0.2 / 0.5 / 1.0 (test_noise_a020 / a050 / a100) | 20261293 narrowband (centre, then noise) |
                    20261294 / 95 / 96 common signal c at rho 0.5 / 0.9 / 1.0
Data: data/T22/<set>/samples/<structure>.npz = the paper population's file with k_common's five excitation keys
replaced (as T11, T13, T17, T20); results/T22_excitation_study/.
"""

from __future__ import annotations

import json
import sys
from functools import partial
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import v_common as V  # noqa: E402

K, H, EC, C = V.K, V.H, V.EC, V.C

T22_DATA = EC.EC_DATA / "T22"
T22_RESULTS = EC.EC_RESULTS / "T22_excitation_study"
NOISE_FIT = EC.EC_DATA / "inputs" / "noise_fit.json"     # shipped input: the chosen measurement-noise level
CHECKS = T22_DATA / "checks"

TRAIN_BASE, TEST_BASE = H.TRAIN_EXC_BASE, H.TEST_EXC_BASE      # 20261125, 20261126 (the white records)
FIT_NOISE_BASE = 20261209
F_FLOOR = 1.5          # Hz: colour gain is flat below the training bandpass
NB_ZETA = 0.02         # input damping of the narrowband resonance
NB_RANGE = (2.0, 15.0)  # Hz, centre frequency
MIXED = {"alpha": (0.0, 2.0), "rho": (0.0, 0.9), "p_nb_on": 0.5, "nb_p": 0.5}
SLOPE_BAND = (1.5, 20.0)

# set -> definition.  list: manifests; base: white-record base; t: record length; mult: noise level x ALPHA_s
# (None = no noise), or alpha_abs: the noise level itself; noise_base; col: colour alpha; nb_p / nb_base; rho / c_base; mixed: bases of the mixed arm's draws
SETS = {
    "noise_trainval": {"role": "trainval", "base": TRAIN_BASE, "t": 60.0, "mult": 1.0, "noise_base": 20261200},
    "mixed_trainval": {"role": "trainval", "base": TRAIN_BASE, "t": 60.0,
                       "mixed": {"draw_base": 20261201, "c_base": 20261202, "nb_base": 20261203}},
    "test_T30": {"role": "test", "base": TEST_BASE, "t": 30.0},
    "test_noise_a020": {"role": "test", "base": TEST_BASE, "t": 60.0, "alpha_abs": 0.2, "noise_base": 20261290},
    "test_noise_a050": {"role": "test", "base": TEST_BASE, "t": 60.0, "alpha_abs": 0.5, "noise_base": 20261291},
    "test_noise_a100": {"role": "test", "base": TEST_BASE, "t": 60.0, "alpha_abs": 1.0, "noise_base": 20261292},
    "test_col1": {"role": "test", "base": TEST_BASE, "t": 60.0, "col": 1.0},
    "test_col2": {"role": "test", "base": TEST_BASE, "t": 60.0, "col": 2.0},
    "test_nb": {"role": "test", "base": TEST_BASE, "t": 60.0, "nb_p": 0.5, "nb_base": 20261293},
    "test_rho05": {"role": "test", "base": TEST_BASE, "t": 60.0, "rho": 0.5, "c_base": 20261294},
    "test_rho09": {"role": "test", "base": TEST_BASE, "t": 60.0, "rho": 0.9, "c_base": 20261295},
    "test_rho10": {"role": "test", "base": TEST_BASE, "t": 60.0, "rho": 1.0, "c_base": 20261296},
}
TRAINVAL_SETS = tuple(k for k, v in SETS.items() if v["role"] == "trainval")
TEST_SETS = tuple(k for k, v in SETS.items() if v["role"] == "test")


def sdir(key: str) -> Path:
    return T22_DATA / key / "samples"


def lists(role: str) -> list[str]:
    if role == "trainval":
        return K.read_list(K.TRAIN600) + K.read_list(K.VAL600)
    return K.read_list(K.TEST_LIST)


def alpha_s() -> float:
    d = json.loads(NOISE_FIT.read_text(encoding="utf-8"))
    if not d.get("pass") or d.get("alpha_s") is None:
        raise RuntimeError("noise_fit.json has no passing alpha_s")
    return float(d["alpha_s"])


def seq(base: int, idx: int) -> np.random.SeedSequence:
    return np.random.SeedSequence([int(base), int(idx)])


# ------------------------------------------------------------------------------------------ input transforms
def _rms(x: np.ndarray) -> np.ndarray:
    return np.sqrt(np.mean(x ** 2, axis=-1, keepdims=True))


def colour(x: np.ndarray, alpha: float, dt: float) -> np.ndarray:
    """Rows of x with PSD ~ f^-alpha above F_FLOOR (flat below), each rescaled to its own input RMS."""
    nt = x.shape[1]
    f = np.fft.rfftfreq(nt, dt)
    y = np.fft.irfft(np.fft.rfft(x, axis=1) * (np.maximum(f, F_FLOOR) ** (-alpha / 2.0)), n=nt, axis=1)
    return y * (_rms(x) / _rms(y))


def resonance_gain(f: np.ndarray, fc: float, zeta: float = NB_ZETA) -> np.ndarray:
    r = f / fc
    return 1.0 / ((1.0 - r ** 2) + 2j * zeta * r)


def narrowband(w: np.ndarray, fc: float, dt: float, rms: np.ndarray) -> np.ndarray:
    """White rows w through the 2nd-order resonance at fc, rescaled to `rms` (per row)."""
    nt = w.shape[1]
    f = np.fft.rfftfreq(nt, dt)
    y = np.fft.irfft(np.fft.rfft(w, axis=1) * resonance_gain(f, fc), n=nt, axis=1)
    return y * (rms / _rms(y))


def _build(white: np.ndarray, col: float, nb_p: float, nb_white, fc, dt: float) -> np.ndarray:
    """colour, then the narrowband mix; every row keeps the RMS of its white row."""
    y = colour(white, col, dt) if col else white
    if nb_p:
        y = np.sqrt(1.0 - nb_p) * y + np.sqrt(nb_p) * narrowband(nb_white, fc, dt, _rms(white))
    return y


def shape_inputs(ag: np.ndarray, imap: np.ndarray, nt: int, *, col: float = 0.0, nb_p: float = 0.0, rho: float = 0.0,
                 nb_seed=None, c_seed=None) -> tuple[np.ndarray, dict]:
    """Transform the independent white support inputs ag (n_in, nt; row j = DOF imap[j, 1] of node imap[j, 0]).

    ag is not modified.  nb_seed / c_seed: SeedSequences of the narrowband stream (centre first, then one white
    row per input) and of the common-signal stream (three white rows, then three narrowband rows if nb_p)."""
    import simulate_uniform_inertial_u3_white_noise as SIM

    dt = float(SIM.DT)
    sigma = float(SIM.SIGMA_AG_MMPS2)
    ref = _rms(ag)
    diag = {"colour_alpha": float(col), "nb_p": float(nb_p), "rho": float(rho)}
    fc = nb_w = None
    if nb_seed is not None:
        g = np.random.default_rng(nb_seed)
        fc = float(g.uniform(*NB_RANGE))
        nb_w = g.standard_normal(ag.shape) if nb_p else None
        diag["nb_centre_hz"] = fc if nb_p else None
    elif nb_p:
        raise ValueError("a narrowband part needs nb_seed")
    x = _build(ag, col, nb_p, nb_w, fc, dt)
    if rho:
        if c_seed is None:
            raise ValueError("rho > 0 needs c_seed")
        g = np.random.default_rng(c_seed)
        c_w = sigma * g.standard_normal((3, nt))
        c_nb = g.standard_normal((3, nt)) if nb_p else None
        c = _build(c_w, col, nb_p, c_nb, fc, dt)
        d = imap[:, 1].astype(int) - 1
        x = np.sqrt(rho) * c[d] + np.sqrt(1.0 - rho) * x
    x = x * (ref / _rms(x))
    diag["input_rms_ratio_min"] = float((_rms(x) / ref).min())
    diag["input_rms_ratio_max"] = float((_rms(x) / ref).max())
    return x, diag


def make_shape(col: float = 0.0, nb_p: float = 0.0, rho: float = 0.0, nb_seed=None, c_seed=None):
    """The `shape` callable for v_common.simulate; None when every option is off (so nothing is touched)."""
    if not (col or nb_p or rho):
        return None
    return partial(shape_inputs, col=col, nb_p=nb_p, rho=rho, nb_seed=nb_seed, c_seed=c_seed)


# ------------------------------------------------------------------------------------------ one record
def record_spec(key: str, idx: int, alpha_s_value: float | None = None) -> dict:
    """Everything one record of set `key` needs for structure index idx: arguments of V.simulate and the draws
    (written to the check file)."""
    d = SETS[key]
    spec = {"set": key, "idx": idx, "seed": seq(d["base"], idx), "t_total": d["t"], "alpha": 0.0, "noise_seed": None,
            "col": float(d.get("col", 0.0)), "nb_p": float(d.get("nb_p", 0.0)), "rho": float(d.get("rho", 0.0)),
            "nb_seed": None, "c_seed": None, "draws": {"white_base": d["base"]}}
    if d.get("mult") or d.get("alpha_abs"):
        if d.get("alpha_abs"):
            spec["alpha"] = float(d["alpha_abs"])
        else:
            if alpha_s_value is None:
                alpha_s_value = alpha_s()
            spec["alpha"] = float(d["mult"]) * alpha_s_value
        spec["noise_seed"] = seq(d["noise_base"], idx)
        spec["draws"].update({"noise_base": d["noise_base"], "alpha_noise": spec["alpha"], "noise_mult": d.get("mult")})
    if d.get("nb_p"):
        spec["nb_seed"] = seq(d["nb_base"], idx)
        spec["draws"]["nb_base"] = d["nb_base"]
    if d.get("rho"):
        spec["c_seed"] = seq(d["c_base"], idx)
        spec["draws"]["c_base"] = d["c_base"]
    if "mixed" in d:
        m = d["mixed"]
        g = np.random.default_rng(seq(m["draw_base"], idx))
        spec["col"] = float(g.uniform(*MIXED["alpha"]))
        spec["rho"] = float(g.uniform(*MIXED["rho"]))
        nb_on = bool(g.random() < MIXED["p_nb_on"])
        spec["nb_p"] = float(MIXED["nb_p"]) if nb_on else 0.0
        spec["nb_seed"] = seq(m["nb_base"], idx)
        spec["c_seed"] = seq(m["c_base"], idx)
        spec["draws"].update({"draw_base": m["draw_base"], "c_base": m["c_base"], "nb_base": m["nb_base"],
                              "colour_alpha": spec["col"], "rho": spec["rho"], "nb_on": nb_on})
    return spec


def simulate_record(S: dict, spec: dict) -> tuple[np.ndarray, dict]:
    shape = make_shape(spec["col"], spec["nb_p"], spec["rho"], spec["nb_seed"], spec["c_seed"])
    a3, diag = V.simulate(S, "supports", spec["seed"], spec["alpha"], spec["t_total"], shape=shape,
                          noise_seed=spec["noise_seed"])
    diag["draws"] = {**spec["draws"], "colour_alpha": spec["col"], "rho": spec["rho"], "nb_p": spec["nb_p"],
                     "nb_centre_hz": diag.get("nb_centre_hz")}
    return a3, diag


# ------------------------------------------------------------------------------------------ input statistics
def input_stats(ag: np.ndarray, imap: np.ndarray, fs: float) -> dict:
    """What the inputs achieved: log-log PSD slope over 1.5-20 Hz, mean inter-support correlation (same direction,
    zero lag), the PSD peak frequency."""
    from scipy.signal import welch

    f, P = welch(ag, fs=fs, window="hamming", nperseg=2048, noverlap=1024, axis=1)
    m = (f >= SLOPE_BAND[0]) & (f <= SLOPE_BAND[1])
    Pm = P.mean(0)
    slope = float(np.polyfit(np.log(f[m]), np.log(Pm[m]), 1)[0])
    corr = []
    d = imap[:, 1]
    for k in (1, 2, 3):
        rows = np.where(d == k)[0]
        if rows.size > 1:
            cc = np.corrcoef(ag[rows])
            corr.append(float(cc[np.triu_indices(rows.size, 1)].mean()))
    return {"slope": slope, "corr_mean": float(np.mean(corr)), "corr_per_dir": corr,
            "psd_peak_hz": float(f[m][np.argmax(Pm[m])]), "f": f, "P": Pm}
