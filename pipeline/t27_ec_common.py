"""Shared, read-only T24 input and seeded EC-17/EC-36 simulation helpers."""
from __future__ import annotations

import json
import os
import re
import stat
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import generate_population_dataset_modes4 as gen
import simulate_uniform_inertial_u3_white_noise as sim
from export_projected_graph import build_projected_graph_from_model

SOURCE = ROOT / "data/T24_unseen_in/samples"
EXC_KEYS = ("x_psd", "x_psd_row_scale", "edge_attr_cpsd", "edge_attr_cpsd_resonance", "edge_attr_cpsd_full")
BASE = 20261301


def files(mock: bool = False) -> list[Path]:
    all_files = sorted(SOURCE.glob("*.npz"))
    if len(all_files) != 500:
        raise RuntimeError(f"expected 500 T24 inputs; found {len(all_files)}")
    if not mock:
        return all_files
    return [p for ng in range(2, 6) for p in [q for q in all_files if f"_Ng{ng}_" in q.name][:2]]


def index(path: Path) -> int:
    return int(re.search(r"_(\d{4})_Ng", path.name).group(1))


def load(path: Path) -> dict:
    with np.load(path, allow_pickle=True) as d:
        return {k: d[k] for k in d.files}


def params(payload: dict) -> dict:
    return json.loads(str(np.asarray(payload["params_json"]).reshape(())))


def solve(sampled: dict, modes: int):
    p = gen.build_solver_params(sampled, n_candidate_modes=modes)
    return gen.run_solver(p, ref_x_fracs=gen.REF_X_FRACS, tol_x=gen.REF_SENSOR_TOL_X)


def response(sr, selected: np.ndarray, idx: int) -> tuple[dict, np.ndarray]:
    model = dict(sr.model)
    model["M_full"] = sr.M_full
    r = sim.simulate_white_noise_from_modal_model(
        model, sr.phi_full, sr.freq_all_hz, selected, zeta=gen.PHASE1_ZETA,
        plot=False, return_time_series=True, use_all_modes=True,
        bandpass_hz=(1.5, 20.0), seed=np.random.SeedSequence([BASE, idx]))
    return r, np.asarray(r["ag_inputs"])


def excitation_features(sr, selected: np.ndarray, idx: int) -> tuple[dict, np.ndarray, np.ndarray]:
    r, ag = response(sr, selected, idx)
    gp = build_projected_graph_from_model(sr.model, include_sensor_map=False)
    gids = np.asarray(gp["graph_node_ids"], dtype=np.int64)
    ei = np.asarray(gp["edge_index"], dtype=np.int64)
    rows = gids - 1
    bins = np.asarray(r["freq_bins_hz"], dtype=float)[:gen.PHASE1_FREQ_BINS]
    a3 = np.asarray(r["a3_abs"], dtype=float)[rows]
    kw = dict(edge_index=ei, freq_bins_hz=bins, a3_abs=a3, fs=float(r["fs"]),
              nperseg=sim.WELCH_NPERSEG, noverlap=sim.WELCH_NOVERLAP, nfft=sim.WELCH_NFFT)
    cp = gen.build_cpsd_edge_payload(matched_freq_hz=np.asarray(sr.freq_all_hz[selected], float), **kw)
    cf = gen.build_cpsd_full_edge_payload(**kw)
    feat = {"x_psd": np.asarray(r["Paa_norm"])[rows, :gen.PHASE1_FREQ_BINS],
            "x_psd_row_scale": np.asarray(r["Paa_row_scale"])[rows],
            "edge_attr_cpsd": cp["edge_attr_cpsd"],
            "edge_attr_cpsd_resonance": cp["edge_attr_cpsd_resonance"],
            "edge_attr_cpsd_full": cf["edge_attr_cpsd_full"]}
    return feat, ag, a3


def record_error(new: dict, old: dict) -> dict:
    out = {}
    for k in EXC_KEYS:
        a, b = np.asarray(new[k], float), np.asarray(old[k], float)
        out[k] = float(np.max(np.abs(a - b) / np.maximum(1, np.abs(b)))) if k == "x_psd_row_scale" else float(np.max(np.abs(a-b)))
    out["max"] = max(out.values())
    return out


def write_sample(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, **payload)
    tmp.replace(path)


def finalize_levels(root: Path, levels: tuple[str, ...], *, study: str) -> None:
    """Write each derived set's index and hashes, then mark its files read-only."""
    import z_common as Z
    for level in levels:
        folder = root / level
        samples = sorted((folder / "samples").glob("*.npz"))
        if not samples:
            raise RuntimeError(f"no samples at {folder}")
        (folder / "test.txt").write_text("\n".join(p.name for p in samples) + "\n", encoding="utf-8")
        (folder / "generation_config.json").write_text(json.dumps({
            "study": study, "level": level, "source": "data/T24_unseen_in",
            "record_seed": "SeedSequence([20261301, idx])", "n_samples": len(samples)}, indent=2), encoding="utf-8")
        Z.write_hash_manifest(folder, folder / "MANIFEST.tsv")
        for p in folder.rglob("*"):
            if p.is_file():
                os.chmod(p, stat.S_IREAD)
