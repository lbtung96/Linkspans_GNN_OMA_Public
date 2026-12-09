"""T24 (EC-15) - two sealed synthetic test sets of new structures: in-range and outside-range.

    python tools/run_stage.py pipeline/z_gen_unseen.py --pilot out --n 4      # pass 1 only: acceptance, MAC
    python tools/run_stage.py pipeline/z_gen_unseen.py --pilot ng6 --n 24     # Ng = 6 feasibility (no data)
    python tools/run_stage.py pipeline/z_gen_unseen.py --run in  --workers 6
    python tools/run_stage.py pipeline/z_gen_unseen.py --run out --workers 6
    python tools/run_stage.py pipeline/z_gen_unseen.py --check                # loading + record checks, no scoring
    python tools/run_stage.py pipeline/z_gen_unseen.py --run t26 --workers 4   # T26 sealed in-range set (2026-12-01)
        (the `in` recipe with new seed bases 20261410 / 20261411; --root / --per-ng for a mock; gates in
        pipeline/z_check_t26.py)

SEALED.  Both sets are scored once, after the training/evaluation protocol is frozen.  This stage never loads a
network; --check only verifies that the samples load (node 400-d, edge 800-d + orientation, labels) and that
a few records re-simulate.

Structures.  The production generator's own functions (generate_population_dataset_modes4: sampling, FE solve,
matcher and MODE_MATCH_CONFIG, assemble_phase1_sample_payload), with the paper's population patches
(s0_generate_population: Ng >= 3 spacing up to 3000 mm; every selected MAC >= 0.85), and one T23 change: Ng = 2
balcony decks are matched against ref_modes_Ng2_Balcony_v2.npz (the others against the production templates).

  in   125 per Ng (2..5).  Generator parameter seed 20261300, drawn as gen.main draws them:
       SeedSequence(20261300).spawn(4), one stream per Ng; candidates in stream order, the first 125 accepted
       per Ng kept.  Pass 1 (solve + match + gate) runs candidates in parallel, but acceptance depends only on
       each candidate's parameters, so the kept set is what gen.main would keep.  Sample index: Ng 2 -> 0..124,
       Ng 3 -> 125..249, Ng 4 -> 250..374, Ng 5 -> 375..499 (gen.main's order).
  out  125 per Ng.  Every structure has exactly one key parameter (OUT_PARAMS) in a band beyond the training
       range, up to 25 % of the range width past the low or high bound; every other parameter is drawn from its
       training range.  Slot s of an Ng (0..124) extrapolates OUT_PARAMS[s % 7] on side ('low', 'high')[(s // 7)
       % 2]; its candidates come from default_rng(SeedSequence([20261302, Ng, s])), the first accepted is kept.
       The structural rules (diagonal pattern, balcony beams/braces) and the acceptance gates are the
       population's; only the extrapolated parameter's range is replaced (for girder spacing the population's
       total-width rule 4500 <= (Ng-1) dy <= 12000 is not applied, since the spacing itself is the
       extrapolated quantity).

Records.  One per structure, the path of data/T13 and data/T11/paper_varexc (h_common.resimulate_payload): white
uncorrelated support acceleration (the simulator's model), 60 s, all 15 FE modes (use_all_modes=True), 1.5-20 Hz
zero-phase bandpass, Welch, row-normalised PSD, 800-d coherency; seed SeedSequence([20261301 | 20261303, idx])
passed explicitly to simulate_white_noise_from_modal_model (assemble_phase1_sample_payload's call, with seed=...).

Output: data/T24_unseen_<set>/samples/t24<set>_<idx>_Ng<ng>_phase1_gnn.npz (the prefix keeps them apart from
the population's and T5's sample_XXXX names), test.txt, summary.csv, candidates.csv, generation_config.json,
MANIFEST.tsv, README.md; results/T24_unseen_test/.
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import platform  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from dataclasses import asdict  # noqa: E402
from datetime import datetime, timezone  # noqa: E402
from pathlib import Path  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")

import numpy as np  # noqa: E402

import z_common as Z  # noqa: E402

NG_VALUES = (2, 3, 4, 5)
NG_OFFSET = {2: 0, 3: 125, 4: 250, 5: 375}
SETS = {
    "in": {"root": Z.T24_IN, "param_seed": Z.T24_IN_PARAM_SEED, "rec_base": Z.T24_IN_REC_BASE},
    "out": {"root": Z.T24_OUT, "param_seed": Z.T24_OUT_PARAM_SEED, "rec_base": Z.T24_OUT_REC_BASE},
    # T26 (2026-12-01): a second sealed in-range set, the `in` recipe with new seed bases (--run t26)
    "t26": {"root": Z.T26_IN, "param_seed": Z.T26_PARAM_SEED, "rec_base": Z.T26_REC_BASE},
}
IN_LIKE = ("in", "t26")          # in-range sets: same generator path, different seed bases
OUT_PARAMS = ("L_mm", "dy_mm", "E", "kz_kN_per_m", "nsm_total_mass_tonne", "bottom_x_frac", "balcony_length_mm")
BAND_FRAC = 0.25
CHUNK = 48


# ------------------------------------------------------------------------------------------------ generator access
def _gen():
    import generate_population_dataset_modes4 as gen
    return gen


_PATCHED: dict = {}


def patched():
    """The population's sampler / validator (s0's exact-string patches), built once per process."""
    if not _PATCHED:
        import s0_generate_population as S0
        gen = _gen()
        _PATCHED["sample"] = S0._rebuild(gen.sample_params_for_ng, S0.DY_OLD, S0.DY_NEW)
        _PATCHED["validate"] = S0._rebuild(gen.validate_sampled_params, S0.VAL_OLD, S0.VAL_NEW)
        _PATCHED["mac_gate"] = float(Z.C.SELECTED_MAC_GATE)
    return _PATCHED


def in_ranges(ng: int) -> dict:
    """Training ranges of the extrapolated parameters (generator + s0 patch)."""
    gen = _gen()
    if ng == 2:
        dy = (4000.0, 4500.0)
    else:
        dy = (max(2000.0, 4500.0 / (ng - 1)), min(Z.C.DY_MAX_NG3PLUS_MM, 12000.0 / (ng - 1)))
    return {"L_mm": (14000.0, 22000.0), "dy_mm": dy, "E": tuple(gen.E_RANGE), "kz_kN_per_m": (17500.0, 22500.0),
            "nsm_total_mass_tonne": (25.0, 35.0), "bottom_x_frac": (0.55, 0.70),
            "balcony_length_mm": (2000.0, 3000.0)}


def band(ng: int, param: str, side: str) -> tuple[float, float]:
    lo, hi = in_ranges(ng)[param]
    w = hi - lo
    return (lo - BAND_FRAC * w, lo) if side == "low" else (hi, hi + BAND_FRAC * w)


def sample_params_out(ng: int, rng: np.random.Generator, param: str, side: str) -> dict:
    """gen.sample_params_for_ng (with s0's spacing patch), draw for draw, with `param` drawn from its band."""
    gen = _gen()
    R = in_ranges(ng)
    rr = {p: (band(ng, p, side) if p == param else R[p]) for p in R}
    L_mm = float(rng.uniform(*rr["L_mm"]))
    Nx = int(rng.integers(15, 26))
    dy_mm = float(rng.uniform(*rr["dy_mm"]))
    diag_pattern = str(rng.choice(gen.DIAG_CHOICES_ALL)) if ng == 4 else str(rng.choice(gen.DIAG_CHOICES_NON_NG4))
    balcony = _sample_balcony_out(rng, L_mm, force=(param == "balcony_length_mm"), length=rr["balcony_length_mm"])
    return {
        "L_mm": L_mm,
        "E": float(rng.uniform(*rr["E"])),
        "rho": float(rng.uniform(*gen.RHO_RANGE)),
        "Nx": Nx,
        "Ng": int(ng),
        "dy_mm": dy_mm,
        "diag_pattern": diag_pattern,
        "spring": {"kx_kN_per_m": float(rng.uniform(1750.0, 2250.0)),
                   "kz_kN_per_m": float(rng.uniform(*rr["kz_kN_per_m"]))},
        "bottom_beam": {"x_frac": float(rng.uniform(*rr["bottom_x_frac"])),
                        "overhang_mm": float(rng.uniform(500.0, 600.0))},
        "balcony": balcony,
        "nsm": {"enable": True, "total_mass_tonne": float(rng.uniform(*rr["nsm_total_mass_tonne"]))},
    }


def _sample_balcony_out(rng, L_mm: float, *, force: bool, length: tuple[float, float]) -> dict:
    """gen.sample_balcony_for_span with the length range replaced; force=True always fits a balcony."""
    gen = _gen()
    enable = bool(rng.random() < 0.5) or force
    if not enable:
        return {"enable": False, "side": "none", "x_center_frac": np.nan, "nBeams": 0, "dx_mm": np.nan,
                "length_mm": np.nan, "edge_beam_enable": False, "brace_enable": False}
    side = str(rng.choice(["left", "right", "both"], p=[1.0 / 6.0, 1.0 / 6.0, 2.0 / 3.0]))
    for _ in range(gen.MAX_BALCONY_TRIES):
        x_center_frac = float(rng.uniform(0.85, 0.92))
        n_beams = int(rng.integers(1, 4))
        dx_mm = float(rng.uniform(500.0, 1000.0))
        length_mm = float(rng.uniform(*length))
        x_c = x_center_frac * L_mm
        centers = x_c + (np.arange(n_beams, dtype=float) - (n_beams - 1) / 2.0) * dx_mm
        margin = 100.0
        if not (np.all(centers - 0.5 * length_mm >= margin) and np.all(centers + 0.5 * length_mm <= L_mm - margin)):
            continue
        both = n_beams > 1
        return {"enable": True, "side": side, "x_center_frac": x_center_frac, "nBeams": n_beams, "dx_mm": dx_mm,
                "length_mm": length_mm, "edge_beam_enable": both, "brace_enable": both}
    raise ValueError("Failed balcony fit rule after retries")


def param_value(sampled: dict, param: str) -> float:
    return float({"L_mm": sampled["L_mm"], "dy_mm": sampled["dy_mm"], "E": sampled["E"],
                  "kz_kN_per_m": sampled["spring"]["kz_kN_per_m"],
                  "nsm_total_mass_tonne": sampled["nsm"]["total_mass_tonne"],
                  "bottom_x_frac": sampled["bottom_beam"]["x_frac"],
                  "balcony_length_mm": sampled["balcony"]["length_mm"]}[param])


def validate(sampled: dict, extrap: dict | None) -> bool:
    """The population's validator; for an extrapolated girder spacing, the spacing is checked against its band
    and the other rules (diagonal pattern, balcony beams) against a spacing inside the training range."""
    v = patched()["validate"]
    if extrap is None or extrap["param"] != "dy_mm":
        return bool(v(sampled))
    a, b = extrap["band"]
    if not (a <= float(sampled["dy_mm"]) <= b):
        return False
    lo, hi = in_ranges(int(sampled["Ng"]))["dy_mm"]
    return bool(v({**sampled, "dy_mm": 0.5 * (lo + hi)}))


def ref_library(sampled: dict):
    """v2 for Ng = 2 balcony decks (T23); the production templates otherwise (as gen.main loads them)."""
    gen = _gen()
    from standalone_mode_matching_mmi import load_reference_mode_library
    ng = int(sampled["Ng"])
    if Z.is_ng2_balcony(sampled):
        return load_reference_mode_library(Z.TEMPLATE_V2.name, target_names=gen.MODE_NAMES)
    if ng == 2:
        return gen.load_reference_library_for_ng_variant(gen.REF_DIR, 2, sampled)
    return gen.load_reference_library_for_ng(gen.REF_DIR, ng)


def solve_match(sampled: dict):
    """FE solve + match + the s0 MAC gate.  Raises ValueError on rejection (as in gen.main)."""
    gen = _gen()
    from standalone_mode_matching_mmi import match_target_modes
    p = gen.build_solver_params(sampled, n_candidate_modes=gen.N_CANDIDATE_MODES)
    sr = gen.run_solver(p, ref_x_fracs=gen.REF_X_FRACS, tol_x=gen.REF_SENSOR_TOL_X)
    lib = ref_library(sampled)
    if sr.phi_u3_rep.shape[0] != np.asarray(lib.primary_u3_targets).shape[0]:
        raise ValueError("Reduced vector dimension mismatch")
    m = match_target_modes(
        phi_u3_candidates=sr.phi_u3_rep, freq_candidates_hz=sr.freq_all_hz, ref_lib=lib,
        config=gen.MODE_MATCH_CONFIG,
        candidate_channels=gen._candidate_channels_from_solve(sr, gen.MODE_MATCH_CONFIG.signature_config),
        candidate_participation=sr.participation, candidate_metadata=gen._candidate_metadata_from_solve(sr))
    mac = np.asarray(m.selected_mac, dtype=float).reshape(-1)
    if np.any(mac < patched()["mac_gate"]):
        raise ValueError(f"selected-mode MAC below {patched()['mac_gate']}: {np.round(mac, 4).tolist()}")
    return sr, m, lib


# ------------------------------------------------------------------------------------------------ pass 1
def pass1(task: dict) -> dict:
    """Solve + match one candidate; the acceptance decision only."""
    import contextlib
    import io
    sampled = json.loads(task["sampled_json"])
    out = {k: task[k] for k in ("set", "ng", "slot", "cand")}
    t0 = time.time()
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            sr, m, lib = solve_match(sampled)
        idx = np.asarray(m.selected_idx, int)
        cells = Z.cell_test(sr.phi_u3_rep[:, idx], int(sampled["Ng"]))
        out.update(accepted=True, reason="", idx=idx.tolist(), mac=np.asarray(m.selected_mac, float).tolist(),
                   freq=np.asarray(sr.freq_all_hz[idx], float).tolist(),
                   cells_pass=all(c["pass"] for c in cells.values()), reference=Path(lib.source_file).name)
    except Exception as exc:  # noqa: BLE001  (gen.main counts every exception as a rejection)
        out.update(accepted=False, reason=f"{type(exc).__name__}: {str(exc)[:160]}")
    out["seconds"] = round(time.time() - t0, 3)
    return out


def draw_in(ng_streams: dict, ng: int, cand: int, which: str = "in") -> dict:
    """Next candidate of Ng's stream (gen.main's order).  ng_streams[ng] = (rng, n_drawn)."""
    rng, n = ng_streams[ng]
    assert n == cand
    ng_streams[ng] = (rng, n + 1)
    try:
        sampled = patched()["sample"](ng, rng)
    except Exception as exc:  # noqa: BLE001
        return {"set": which, "ng": ng, "slot": -1, "cand": cand, "pre_reject": f"sampling: {exc}"}
    if not patched()["validate"](sampled):
        return {"set": which, "ng": ng, "slot": -1, "cand": cand, "pre_reject": "validate"}
    return {"set": which, "ng": ng, "slot": -1, "cand": cand, "sampled_json": _gen().to_json(sampled),
            "extrap": None}


def draw_out(slot_streams: dict, ng: int, slot: int, cand: int) -> dict:
    key = (ng, slot)
    if key not in slot_streams:
        slot_streams[key] = (np.random.default_rng(np.random.SeedSequence([Z.T24_OUT_PARAM_SEED, ng, slot])), 0)
    rng, n = slot_streams[key]
    assert n == cand
    slot_streams[key] = (rng, n + 1)
    param = OUT_PARAMS[slot % len(OUT_PARAMS)]
    side = ("low", "high")[(slot // len(OUT_PARAMS)) % 2]
    extrap = {"param": param, "side": side, "band": list(band(ng, param, side)),
              "train_range": list(in_ranges(ng)[param]), "band_frac": BAND_FRAC}
    try:
        sampled = sample_params_out(ng, rng, param, side)
    except Exception as exc:  # noqa: BLE001
        return {"set": "out", "ng": ng, "slot": slot, "cand": cand, "pre_reject": f"sampling: {exc}", "extrap": extrap}
    if not validate(sampled, extrap):
        return {"set": "out", "ng": ng, "slot": slot, "cand": cand, "pre_reject": "validate", "extrap": extrap}
    v = param_value(sampled, param)
    lo, hi = extrap["train_range"]
    extrap["value"] = v
    extrap["beyond_frac_of_width"] = ((lo - v) if side == "low" else (v - hi)) / (hi - lo)
    return {"set": "out", "ng": ng, "slot": slot, "cand": cand, "sampled_json": _gen().to_json(sampled),
            "extrap": extrap}


def run_pass1(which: str, workers: int, per_ng: int, log: list, max_cand: int = 4000) -> dict:
    """Candidates until `per_ng` accepted per Ng (in) / every slot filled (out).  Returns {(ng, slot): row}."""
    t0 = time.time()
    chosen: dict = {}
    if which in IN_LIKE:
        ss = np.random.SeedSequence(SETS[which]["param_seed"]).spawn(len(NG_VALUES))
        streams = {ng: (np.random.default_rng(s), 0) for ng, s in zip(NG_VALUES, ss)}
        results: dict = {ng: [] for ng in NG_VALUES}          # in draw order
        nxt = {ng: 0 for ng in NG_VALUES}

        def n_acc(ng):
            return sum(1 for r in results[ng] if r.get("accepted"))
        while True:
            pending = [ng for ng in NG_VALUES if n_acc(ng) < per_ng]
            if not pending:
                break
            tasks, pre = [], []
            for ng in pending:
                for _ in range(CHUNK):
                    c = draw_in(streams, ng, nxt[ng], which)
                    nxt[ng] += 1
                    if nxt[ng] > max_cand:
                        raise RuntimeError(f"Ng {ng}: more than {max_cand} candidates")
                    (pre if "pre_reject" in c else tasks).append(c)
            with ProcessPoolExecutor(max_workers=workers) as ex:      # a fresh pool per batch
                res = list(ex.map(pass1, tasks))
            for c in pre:
                res.append({k: c[k] for k in ("set", "ng", "slot", "cand")} | {"accepted": False,
                                                                                "reason": c["pre_reject"]})
            for r in res:
                r["sampled_json"] = next((t["sampled_json"] for t in tasks if t["cand"] == r["cand"]
                                          and t["ng"] == r["ng"]), None)
                results[r["ng"]].append(r)
            for ng in NG_VALUES:
                results[ng].sort(key=lambda r: r["cand"])
            log.extend(res)
            print(f"[pass1 {which}] " + "  ".join(f"Ng{ng} {min(n_acc(ng), per_ng)}/{per_ng} of {nxt[ng]}"
                                               for ng in NG_VALUES) + f"  ({time.time() - t0:.0f} s)", flush=True)
        for ng in NG_VALUES:
            acc = [r for r in results[ng] if r.get("accepted")][:per_ng]
            last = acc[-1]["cand"]
            for slot, r in enumerate(acc):
                chosen[(ng, slot)] = {**r, "slot": slot}
            # what gen.main would have drawn: candidates up to the last kept one
            for r in results[ng]:
                r["within_gen_main"] = r["cand"] <= last
    else:
        streams: dict = {}
        nxt = {(ng, s): 0 for ng in NG_VALUES for s in range(per_ng)}
        open_slots = set(nxt)
        extraps: dict = {}
        while open_slots:
            tasks, pre = [], []
            for key in sorted(open_slots):
                for _ in range(2):                              # two candidates per open slot per round
                    c = draw_out(streams, key[0], key[1], nxt[key])
                    nxt[key] += 1
                    if nxt[key] > 200:
                        raise RuntimeError(f"slot {key}: more than 200 candidates")
                    (pre if "pre_reject" in c else tasks).append(c)
            with ProcessPoolExecutor(max_workers=workers) as ex:
                res = list(ex.map(pass1, tasks))
            for c in pre:
                res.append({k: c[k] for k in ("set", "ng", "slot", "cand")} | {"accepted": False,
                                                                                "reason": c["pre_reject"]})
            tmap = {(t["ng"], t["slot"], t["cand"]): t for t in tasks + pre}
            for r in res:
                t = tmap[(r["ng"], r["slot"], r["cand"])]
                r["sampled_json"] = t.get("sampled_json")
                r["extrap"] = t.get("extrap")
            log.extend(res)
            by_slot: dict = {}
            for r in sorted(res, key=lambda r: r["cand"]):
                by_slot.setdefault((r["ng"], r["slot"]), []).append(r)
            for key, rr in by_slot.items():
                if key in chosen:
                    continue
                acc = [r for r in rr if r.get("accepted")]
                if acc:
                    chosen[key] = acc[0]
                    open_slots.discard(key)
            print(f"[pass1 out] filled {len(chosen)}/{len(nxt)}  candidates {sum(nxt.values())}  "
                  f"({time.time() - t0:.0f} s)", flush=True)
    return chosen


# ------------------------------------------------------------------------------------------------ pass 2
def sample_name(which: str, idx: int, ng: int) -> str:
    return f"{Z.T24_PREFIX[which]}_{idx:04d}_Ng{ng}_phase1_gnn.npz"


def build_sample(task: dict) -> dict:
    """Re-solve + re-match the accepted structure (must give pass 1's selection), simulate its own record with an
    explicit seed through the generator's assemble path, write the sample."""
    import contextlib
    import io
    gen = _gen()
    import simulate_uniform_inertial_u3_white_noise as SIM
    sampled = json.loads(task["sampled_json"])
    idx = int(task["idx"])
    seed = np.random.SeedSequence([int(task["rec_base"]), idx])
    t0 = time.time()
    with contextlib.redirect_stdout(io.StringIO()):
        sr, m, lib = solve_match(sampled)
    sel = np.asarray(m.selected_idx, dtype=int)
    if sel.tolist() != list(task["expected_idx"]):
        return {"idx": idx, "ok": False, "error": f"re-match {sel.tolist()} != pass 1 {task['expected_idx']}"}
    if gen.simulate_white_noise_from_modal_model is not SIM.simulate_white_noise_from_modal_model:
        raise RuntimeError("the generator's simulate function is not the simulator module's")
    orig = SIM.simulate_white_noise_from_modal_model

    def simulate_with_seed(*a, **k):
        if "seed" in k:
            raise RuntimeError("assemble_phase1_sample_payload passed a seed")
        return orig(*a, seed=seed, **k)

    freqs_4 = sr.freq_all_hz[sel]
    phi_u3_4 = sr.phi_u3_rep[:, sel]
    gen.simulate_white_noise_from_modal_model = simulate_with_seed
    try:
        payload = gen.assemble_phase1_sample_payload(
            sample_id=idx, sampled=sampled, solve_res=sr, match_res=m,
            matcher_config_json=json.dumps(asdict(gen.MODE_MATCH_CONFIG), sort_keys=True),
            reference_file=str(lib.source_file), freqs_4=freqs_4, phi_u3_4=phi_u3_4, S4=gen.compute_S(phi_u3_4),
            bandpass=True)
    finally:
        gen.simulate_white_noise_from_modal_model = orig
    payload["t24_set"] = np.asarray(task["set"])
    payload["excitation_seed_base"] = np.asarray(int(task["rec_base"]), dtype=np.int64)
    payload["excitation_seed_index"] = np.asarray(idx, dtype=np.int64)
    payload["t24_extrapolation_json"] = np.asarray(json.dumps(task.get("extrap")))
    out = Path(task["out_dir"]) / sample_name(task["set"], idx, int(sampled["Ng"]))
    tmp = out.with_suffix(".tmp.npz")
    np.savez(tmp, **payload)
    os.replace(tmp, out)
    row = gen.build_summary_row(sample_id=idx, sampled=sampled, freqs_4=freqs_4, S4=gen.compute_S(phi_u3_4),
                                mac4=np.asarray(m.selected_mac, float), selected_idx=sel)
    row["sample"] = out.name
    row["reference_file"] = Path(lib.source_file).name
    if task.get("extrap"):
        row.update({f"extrap_{k}": (json.dumps(v) if isinstance(v, list) else v) for k, v in task["extrap"].items()})
    return {"idx": idx, "ok": True, "row": row, "seconds": round(time.time() - t0, 2)}


def run_set(which: str, workers: int, per_ng: int = Z.T24_PER_NG) -> int:
    spec = SETS[which]
    root = spec["root"]
    samples = root / "samples"
    samples.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    meta = {"stage": "z_gen_unseen", "set": which, "sealed": True, "per_ng": per_ng,
            "param_seed": spec["param_seed"], "record_seed_base": spec["rec_base"],
            "record_seed": f"SeedSequence([{spec['rec_base']}, idx])",
            "templates": {"Ng2_balcony": Z.TEMPLATE_V2.name, "Ng2_no_balcony": "ref_modes_Ng2_No_bal.npz",
                          "Ng3-5": "ref_modes_Ng{Ng}.npz"},
            "template_v2_sha256": Z.sha256_file(Z.TEMPLATE_V2),
            "population_patches": {"dy_max_ng3plus_mm": Z.C.DY_MAX_NG3PLUS_MM,
                                   "selected_mac_gate": Z.C.SELECTED_MAC_GATE},
            "simulation": {"excitation": "white uncorrelated support acceleration (simulator default)",
                           "t_total_s": 60.0, "use_all_modes": True, "bandpass_hz": [1.5, 20.0],
                           "path": "generate_population_dataset_modes4.assemble_phase1_sample_payload(bandpass=True)"
                                   " with seed=SeedSequence([base, idx]) passed to simulate_white_noise_from_modal_model"},
            "python": sys.executable, "numpy": np.__version__, "platform": platform.platform(),
            "started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    if which == "out":
        meta["extrapolation"] = {"params": list(OUT_PARAMS), "band_frac_of_range_width": BAND_FRAC,
                                 "slot_rule": "param = OUT_PARAMS[slot % 7], side = (low, high)[(slot // 7) % 2]",
                                 "slot_stream": "default_rng(SeedSequence([20261302, Ng, slot]))",
                                 "ranges": {ng: {p: {"train": in_ranges(ng)[p], "low": band(ng, p, "low"),
                                                     "high": band(ng, p, "high")} for p in OUT_PARAMS}
                                            for ng in NG_VALUES}}
    (root / "generation_config.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")

    chosen_f = root / "chosen.json"
    if chosen_f.exists():
        chosen = {tuple(map(int, k.split("_"))): v for k, v in json.loads(chosen_f.read_text("utf-8")).items()}
        print(f"[pass1 {which}] read {len(chosen)} accepted structures from {chosen_f.name}")
    else:
        log: list = []
        chosen = run_pass1(which, workers, per_ng, log)
        Z.write_csv(root / "candidates.csv", [{k: (json.dumps(v) if isinstance(v, (list, dict)) else v)
                                                for k, v in r.items() if k != "sampled_json"} for r in log])
        chosen_f.write_text(json.dumps({f"{k[0]}_{k[1]}": v for k, v in chosen.items()}), encoding="utf-8")
    meta["pass1_seconds"] = round(time.time() - t0, 1)

    tasks = []
    for (ng, slot), r in sorted(chosen.items()):
        idx = NG_OFFSET[ng] + slot
        if (samples / sample_name(which, idx, ng)).exists():
            continue
        tasks.append({"set": which, "idx": idx, "sampled_json": r["sampled_json"], "expected_idx": r["idx"],
                      "rec_base": spec["rec_base"], "out_dir": str(samples), "extrap": r.get("extrap")})
    print(f"[pass2 {which}] {len(chosen)} structures, {len(tasks)} to simulate", flush=True)
    rows_f = root / "_rows_partial.jsonl"
    failures = []
    for b in range(0, len(tasks), 30):
        chunk = tasks[b:b + 30]
        with ProcessPoolExecutor(max_workers=workers) as ex:              # a fresh pool per batch
            for res in ex.map(build_sample, chunk):
                if res["ok"]:
                    with rows_f.open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps(res["row"], default=Z._json_default) + "\n")
                else:
                    failures.append(res)
        print(f"[pass2 {which}] {min(b + 30, len(tasks))}/{len(tasks)}  ({time.time() - t0:.0f} s)", flush=True)
    if failures:
        Z.write_json(root / "pass2_failures.json", failures)
        print(f"[FAIL] {len(failures)} structures failed pass 2: {failures[:3]}")
        return 1
    rows = {}
    for line in rows_f.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        rows[r["sample_id"]] = r
    rows = [rows[k] for k in sorted(rows)]
    if len(rows) != 4 * per_ng or len(list(samples.glob("*.npz"))) != 4 * per_ng:
        raise RuntimeError(f"{len(rows)} summary rows / {len(list(samples.glob('*.npz')))} files, "
                           f"expected {4 * per_ng}")
    Z.write_csv(root / "summary.csv", rows)
    (root / "test.txt").write_text("\n".join(r["sample"] for r in rows) + "\n", encoding="utf-8")
    meta["finished_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    meta["seconds"] = round(time.time() - t0, 1)
    (root / "generation_config.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    write_readme(which)
    man = Z.write_hash_manifest(root, root / "MANIFEST.tsv")
    print(f"[done] {which}: {len(rows)} samples, {meta['seconds']:.0f} s; manifest {man}")
    return 0


def write_readme(which: str) -> None:
    spec = SETS[which]
    root = spec["root"]
    if which == "t26":
        lines = ["# T26 sealed in-range test set (SEALED)", "",
                 "**Sealed.** 500 new in-range structures (125 per Ng 2-5), generated 2026-12-01 because T24_unseen_in "
                 "was scored more than once. No network has been loaded or scored on this set; it is scored once, "
                 "after the recommended model and edge input are fixed. Do not use it for model selection, tuning or "
                 "any intermediate check.", "",
                 "Written by `pipeline/z_gen_unseen.py --run t26` (the T24 `in` recipe, new seed bases); gates by "
                 "`pipeline/z_check_t26.py`, `results/T26_sealed/`.", "",
                 f"- structures: parameter seed {spec['param_seed']}, `SeedSequence({spec['param_seed']}).spawn(4)`, "
                 "one stream per Ng, gen.main's draw order",
                 f"- records: one per structure, `SeedSequence([{spec['rec_base']}, idx])`, white uncorrelated support "
                 "excitation, 60 s, all 15 FE modes, 1.5-20 Hz bandpass (the path of data/T13 and T24)",
                 "- labels: Ng = 2 balcony decks matched against `ref_modes_Ng2_Balcony_v2.npz` (T23); the others "
                 "against the production templates; every selected MAC >= 0.85. Labels are v2-native: label_set "
                 "'orig' and 'v2' read the same values.",
                 "- files: `samples/t26in_<idx>_Ng<ng>_phase1_gnn.npz` (Ng 2 -> 0-124, 3 -> 125-249, 4 -> 250-374, "
                 "5 -> 375-499), `test.txt`, `summary.csv`, `candidates.csv`, `chosen.json`, "
                 "`generation_config.json`, `MANIFEST.tsv` (SHA-256 of every file). Read-only."]
        (root / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        return
    lines = [f"# T24 unseen test set: {which}-range (SEALED)", "",
             "**Sealed.** These 500 structures are scored once, after the training and evaluation protocol is frozen "
             "(epochs, seeds, checkpoint rule, label set). No network has been scored on them. Do not use them for "
             "model selection, tuning or any intermediate check.", "",
             "Written by `pipeline/z_gen_unseen.py --run " + which + "` (see its docstring and "
             "`results/T24_unseen_test/README.md`).", "",
             f"- structures: 125 per Ng (2-5); parameter seed {spec['param_seed']}",
             f"- records: one per structure, `SeedSequence([{spec['rec_base']}, idx])`, white uncorrelated support "
             "excitation, 60 s, all 15 FE modes, 1.5-20 Hz bandpass (the path of data/T13 and data/T11/paper_varexc)",
             "- labels: Ng = 2 balcony decks matched against `ref_modes_Ng2_Balcony_v2.npz` (T23); the others against "
             "the production templates. Labels are v2-native: label_set 'orig' and 'v2' read the same values.",
             "- files: `samples/<prefix>_<idx>_Ng<ng>_phase1_gnn.npz`, `test.txt` (the 500 names), `summary.csv`, "
             "`candidates.csv` (every candidate and why it was rejected), `chosen.json`, `generation_config.json`, "
             "`MANIFEST.tsv` (SHA-256 of every file)."]
    if which == "out":
        lines += ["- every structure has exactly one key parameter in a band up to 25 % of the training range width "
                  "beyond the low or high bound (`summary.csv` columns `extrap_*`); inference only"]
    (root / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


# ------------------------------------------------------------------------------------------------ pilots
def pilot(which: str, n: int, workers: int) -> int:
    t0 = time.time()
    tasks = []
    if which == "out":
        streams: dict = {}
        for ng in NG_VALUES:
            for slot in range(n * len(OUT_PARAMS) * 2):
                for cand in range(1):
                    tasks.append(draw_out(streams, ng, slot, cand))
    elif which == "in":
        ss = np.random.SeedSequence(Z.T24_IN_PARAM_SEED).spawn(len(NG_VALUES))
        streams = {ng: (np.random.default_rng(s), 0) for ng, s in zip(NG_VALUES, ss)}
        for ng in NG_VALUES:
            for cand in range(n):
                tasks.append(draw_in(streams, ng, cand))
    elif which == "ng6":
        # feasibility only: the population's sampler and gates at Ng = 6, its own throwaway parameter stream
        # (SeedSequence([20261302, 6, 9999]); nothing is simulated or written under data/)
        rng = np.random.default_rng(np.random.SeedSequence([Z.T24_OUT_PARAM_SEED, 6, 9999]))
        for cand in range(n):
            try:
                s = patched()["sample"](6, rng)
                ok = patched()["validate"](s)
                tasks.append({"set": "ng6", "ng": 6, "slot": -1, "cand": cand, "sampled_json": _gen().to_json(s)}
                             if ok else {"set": "ng6", "ng": 6, "slot": -1, "cand": cand, "pre_reject": "validate"})
            except Exception as exc:  # noqa: BLE001
                tasks.append({"set": "ng6", "ng": 6, "slot": -1, "cand": cand, "pre_reject": f"sampling: {exc}"})
    run = [t for t in tasks if "pre_reject" not in t]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        res = list(ex.map(pass1, run))
    for t, r in zip(run, res):
        r["extrap"] = t.get("extrap")
        r["sampled_json"] = t["sampled_json"]
    res += [{k: t.get(k) for k in ("set", "ng", "slot", "cand", "extrap")} | {"accepted": False,
                                                                              "reason": t["pre_reject"]}
            for t in tasks if "pre_reject" in t]
    summ: dict = {"which": which, "n_candidates": len(tasks), "seconds": round(time.time() - t0, 1), "by": {}}
    groups: dict = {}
    for r in res:
        g = f"Ng{r['ng']}" if which != "out" else f"Ng{r['ng']}/{r['extrap']['param']}/{r['extrap']['side']}"
        groups.setdefault(g, []).append(r)
        if which == "out":
            groups.setdefault(f"all/{r['extrap']['param']}", []).append(r)
    for g, rr in sorted(groups.items()):
        acc = [r for r in rr if r.get("accepted")]
        macs = np.array([min(r["mac"]) for r in acc]) if acc else np.array([np.nan])
        summ["by"][g] = {"n": len(rr), "accepted": len(acc), "rate": round(len(acc) / len(rr), 3),
                         "min_mac_median": float(np.nanmedian(macs)), "min_mac_min": float(np.nanmin(macs)),
                         "cells_pass": sum(bool(r.get("cells_pass")) for r in acc),
                         "reasons": sorted({r["reason"][:60] for r in rr if not r.get("accepted")})[:4]}
    Z.T24_RESULTS.mkdir(parents=True, exist_ok=True)
    Z.write_json(Z.T24_RESULTS / f"pilot_{which}.json", summ)
    for g, s in summ["by"].items():
        print(f"{g:<40} {s['accepted']:3d}/{s['n']:3d}  min-MAC median {s['min_mac_median']:.3f} "
              f"min {s['min_mac_min']:.3f}  cells {s['cells_pass']}")
    print(f"[pilot {which}] {summ['seconds']} s")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--pilot", choices=["in", "out", "ng6"])
    g.add_argument("--run", choices=["in", "out", "t26"])
    g.add_argument("--check", action="store_true")
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--root", default=None, help="--run t26 only: output folder (default data/T26_sealed_in); "
                    "a mock goes to data/T26_sealed_in_mock")
    ap.add_argument("--per-ng", type=int, default=Z.T24_PER_NG, help="--run t26 only: structures per Ng (mock: 2)")
    a = ap.parse_args()
    if not Z.TEMPLATE_V2.exists():
        raise SystemExit("ref_modes_Ng2_Balcony_v2.npz missing: pipeline/z_relabel.py --template")
    if a.pilot:
        return pilot(a.pilot, a.n, a.workers)
    if a.run == "t26":
        if a.root:
            SETS["t26"]["root"] = Path(a.root).resolve()
        return run_set("t26", a.workers, a.per_ng)
    if a.run:
        return run_set(a.run, a.workers)
    import z_check_t24
    return z_check_t24.main()


if __name__ == "__main__":
    sys.exit(main())
