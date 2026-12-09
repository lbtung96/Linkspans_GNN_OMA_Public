"""Record-free exact continuous-time response PSD for EC-17 modal truncation."""
from __future__ import annotations

import argparse
import contextlib
import io
import os
import sys
import time

for _thread_var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_thread_var] = "1"

import numpy as np
from scipy.linalg import eigh

import t27_ec_common as C


def one(path) -> list[dict]:
    from grid_modal_Kinematic_MPC import assemble_KM_3d_with_nsm, add_nodal_springs, build_rigid_mpc_T, gdof0
    from simulate_uniform_inertial_u3_white_noise import build_influence_matrix
    t0 = time.perf_counter()
    p = C.gen.build_solver_params(C.params(C.load(path)), n_candidate_modes=15)
    with contextlib.redirect_stdout(io.StringIO()):
        model = C.gen.build_grid_model_3d_upgraded_v22(p)
        kfull, mfull = assemble_KM_3d_with_nsm(model)
        kfull = add_nodal_springs(kfull, model)
    T, keep = build_rigid_mpc_T(model)
    kred = (T.T @ kfull @ T).tocsc()
    mred = (T.T @ mfull @ T).tocsc()
    full_to_red = np.full(kfull.shape[0], -1, int)
    full_to_red[keep] = np.arange(len(keep))
    fixed = np.zeros(kred.shape[0], bool)
    for nid, dof, _ in model["bc"]:
        red = full_to_red[gdof0(int(nid), int(dof))]
        if red >= 0:
            fixed[red] = True
    free = np.where(~fixed)[0]
    lam, vec = eigh(kred[free][:, free].toarray(), mred[free][:, free].toarray(), check_finite=False)
    keep_mode = lam > 0
    lam, vec = lam[keep_mode], vec[:, keep_mode]
    freq = np.sqrt(lam) / (2 * np.pi)
    with contextlib.redirect_stdout(io.StringIO()):
        check = C.solve(C.params(C.load(path)), 15)
    phi_red = np.zeros((kred.shape[0], len(freq)))
    phi_red[free] = vec
    phi = np.asarray(T @ phi_red)
    # The sparse solve generated the stored records. Check its 15-mode set
    # against the dense solve; a mass-weighted subspace check also permits
    # arbitrary signs and rotations within repeated eigenvalues.
    freq_rel = float(np.max(abs(freq[:15] - check.freq_all_hz) / np.maximum(1, check.freq_all_hz)))
    overlap = phi[:, :15].T @ (mfull @ check.phi_full)
    subspace_mac_min = float(np.linalg.svd(overlap, compute_uv=False)[-1] ** 2)
    stored = C.load(path)
    selected = np.asarray(stored["matched_mode_indices"], int)
    stored_freq_error = float(np.max(abs(check.freq_all_hz[selected] - stored["matched_freq_hz"])))
    if freq_rel > 1e-6 or subspace_mac_min < 1 - 1e-6 or stored_freq_error > 1e-5:
        raise RuntimeError(f"dense/eigsh first-15 gate failed: {path.name}: "
                           f"freq_rel={freq_rel:.3g}, subspace_mac_min={subspace_mac_min:.9g}, "
                           f"stored_freq_error_hz={stored_freq_error:.3g}")
    gp = C.build_projected_graph_from_model(model, include_sensor_map=False)
    gids = np.asarray(gp["graph_node_ids"], int)
    zrow = np.array([gdof0(int(g), 3) for g in gids])
    support = C.sim._resolve_support_nodes(model)
    R, _ = build_influence_matrix(model, support, [1, 2, 3])
    gamma = np.asarray(phi.T @ (mfull @ R))
    Rz = R[zrow].toarray()
    phiz = phi[zrow]
    if len(freq) < 30 or freq[199] < 100:
        raise RuntimeError(f"all-mode spectrum did not bracket 100 Hz: {path.name}")
    n100 = int(np.searchsorted(freq, 100))
    n20 = int(np.searchsorted(freq, 20))
    bins = np.arange(C.gen.PHASE1_FREQ_BINS) * C.sim.FS / C.sim.WELCH_NFFT
    spectra = np.zeros((4, len(bins), len(gids)))
    counts = (15, 30, n100, len(freq))
    for b, f in enumerate(bins):
        omega = 2 * np.pi * f
        h = omega ** 2 / ((2 * np.pi * freq) ** 2 - omega ** 2 + 2j * C.gen.PHASE1_ZETA * (2 * np.pi * freq) * omega)
        for i, n in enumerate(counts):
            transfer = phiz[:, :n] @ (h[:n, None] * gamma[:n]) + Rz
            spectra[i, b] = np.sum(abs(transfer) ** 2, axis=1)
    out = []
    for i, level in enumerate(("m15", "m30", "mN100")):
        for band, mask in (("1p5_20", (bins >= 1.5) & (bins <= 20)), ("0_39", bins <= 39)):
            delta = spectra[i, mask] - spectra[3, mask]
            ref = spectra[3, mask]
            out.append({"sample": path.name, "idx": C.index(path), "Ng": int(p["Ng"]), "level": level,
                        "band": band, "n_modes": counts[i], "all_modes": counts[3],
                        "rel_l2": float(np.linalg.norm(delta) / np.linalg.norm(ref)),
                        "rel_max": float(np.max(abs(delta)) / np.max(ref)),
                        "gate_freq_rel": freq_rel, "gate_subspace_mac_min": subspace_mac_min,
                        "gate_stored_freq_error_hz": stored_freq_error,
                        "n_modes_below_20_hz": n20,
                        "seconds": time.perf_counter() - t0})
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    from concurrent.futures import ProcessPoolExecutor
    files = C.files(mock=a.mock)
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        rows = [r for group in pool.map(one, files) for r in group]
    out = C.ROOT / "results/T27_downstream_orient/ec17_truncation" / ("_mock" if a.mock else "")
    out.mkdir(parents=True, exist_ok=True)
    import d_common as D
    D.write_csv(out / "analytic.csv", rows)
    print(f"exact response PSD: {len(files)} decks, {len(rows)} rows")
    gates = [r for r in rows if r["level"] == "m15" and r["band"] == "1p5_20"]
    print(f"gate failures: 0; previous 1e-8 frequency threshold exceeded: "
          f"{sum(r['gate_freq_rel'] > 1e-8 for r in gates)}; "
          f"max frequency relative error: {max(r['gate_freq_rel'] for r in gates):.3g}; "
          f"minimum subspace MAC: {min(r['gate_subspace_mac_min'] for r in gates):.9g}")
    print(f"decks with a mode below 20 Hz missing at 15 modes: "
          f"{sum(r['n_modes_below_20_hz'] > 15 for r in gates)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
