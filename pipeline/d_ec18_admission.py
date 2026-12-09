"""T25 / EC-18 analysis 1 - the population admission rule: proposed vs retained structure parameters.

    python tools/run_stage.py pipeline/d_ec18_admission.py --workers 4
    python tools/run_stage.py pipeline/d_ec18_admission.py --skip-v2          # no FE (no Ng = 2 balcony v2 re-match)

Reviewer comment (EC-18): independent parameter draws followed by rejection do not necessarily give independent
or uniform retained samples.  This stage measures how far the admitted population departs from the proposal.

Replay.  data/population was made by generate_population_dataset_modes4.main() under s0_generate_population's
patches: one RNG stream per Ng (SeedSequence(20260507).spawn(4)), candidates drawn one after the other by
sample_params_for_ng(ng, rng), a candidate is then validated, solved (FE) and matched; a failure of any of these
discards the candidate and the loop draws the next one from the SAME stream, until 1375 are accepted.  The
generator RNG is passed to nothing but sample_params_for_ng (no solver, no matcher, no balcony-fit retry uses a
different stream), so the sequence of proposed candidates does not depend on the FE or matching outcomes: the draws
alone, replayed in order, are the proposal set.  Which candidates were rejected, and why, is known from the
generator's own log, data/population/failures.log (one block per rejected attempt: Ng, attempt number, reason,
the full parameter dict).  Candidates not in that log were accepted, in order, as samples sample_0000.. .

Gate (checked before any statistic; the stage stops if one fails, results/.../gates.json):
  G1  the accepted candidates of the replay equal data/population/summary.csv, row for row in order, for all 16
      stored parameters, and the balcony centre fraction (not in summary.csv) equals params_json of the sample file;
  G2  every logged rejected candidate's parameter dict equals the replay's candidate at that attempt number;
  G3  the number of rejections per Ng and reason equals data/inputs/s1_rejections.csv (broadband arm), and no
      candidate was rejected unlogged (validate_sampled_params never fired);
  G4  (needs FE, skipped with --skip-v2) the original Ng = 2 balcony template, re-run on the 444 rejected Ng = 2
      balcony candidates, gives the logged rejection reason for every one.
The `proposal` is the output of the sampler (including its own balcony-fit retry rule), i.e. everything the
admission test saw; `retained` is the 5500 of summary.csv; `rejected` is the rest.

Ng = 2 balcony, v2 template (T23).  The population was admitted against ref_modes_Ng2_Balcony.npz, whose B2/T2
columns are wrong (results/T23_relabel_ng2/README.md).  The 444 rejected Ng = 2 balcony candidates are re-solved and
re-matched against ref_modes_Ng2_Balcony_v2.npz with the generator's matcher and the s0 gate (every selected MAC >=
0.85), 4 processes, fresh pool per batch, partial results written as they come.  T23 re-ran these but kept only the
count (70 would pass); the per-candidate table here is new.  The 568 accepted Ng = 2 balcony structures all
pass v2 (data/labels_v2/index.csv, T23 gate).

Outputs (results/T25_downstream/ec18/): candidates.csv.gz, marginals.csv, marginals_categorical.csv,
correlations.csv, rejection_rates.csv, ng2_balcony_v2_rejected.csv, gates.json, summary.json,
fig_ec18_admission.png / .pdf.
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import csv  # noqa: E402
import gzip  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
for _p in (str(REPO), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

POP = REPO / "data" / "population"
OUT = REPO / "results" / "T25_downstream" / "ec18"
SEED = 20260507
NG_CHOICES = (2, 3, 4, 5)
TARGET = 1375
MAC_GATE = 0.85
TEMPLATE_ORIG = "ref_modes_Ng2_Balcony.npz"
TEMPLATE_V2 = "ref_modes_Ng2_Balcony_v2.npz"
PERM_SEED = 20261401

# sampled parameters (columns of candidates.csv.gz), and how each is treated
CONT = ["L_mm", "dy_mm", "E", "rho", "kx_kN_per_m", "kz_kN_per_m", "bottom_x_frac", "bottom_overhang_mm",
        "nsm_mass_tonne", "balcony_x_center_frac", "balcony_dx_mm", "balcony_length_mm"]   # balcony ones: balcony decks only
ORDINAL = ["Nx", "balcony_nBeams"]                                     # KS on the discrete values
NOMINAL = ["balcony_enable", "balcony_side", "diag_pattern"]           # total-variation distance
DERIVED = ["width_mm", "slenderness_L_over_width", "bay_length_mm"]    # functions of sampled parameters
BALCONY_ONLY = {"balcony_x_center_frac", "balcony_dx_mm", "balcony_length_mm", "balcony_nBeams", "balcony_side"}
CORR_PARAMS = ["L_mm", "Nx", "dy_mm", "E", "rho", "kx_kN_per_m", "kz_kN_per_m", "bottom_x_frac",
               "bottom_overhang_mm", "nsm_mass_tonne", "balcony_enable", "balcony_nBeams",
               "balcony_x_center_frac", "balcony_dx_mm", "balcony_length_mm"]
SAMPLED = CONT[:9] + ["Nx", "diag_pattern", "balcony_enable", "balcony_side", "balcony_nBeams",
                      "balcony_x_center_frac", "balcony_dx_mm", "balcony_length_mm"]
SUMMARY_COLS = ["L_mm", "E", "rho", "Nx", "dy_mm", "diag_pattern", "kx_kN_per_m", "kz_kN_per_m", "bottom_x_frac",
                "bottom_overhang_mm", "balcony_enable", "balcony_side", "balcony_nBeams", "balcony_dx_mm",
                "balcony_length_mm", "nsm_mass_tonne"]


# ------------------------------------------------------------------------------------------------ replay
def flat(s: dict) -> dict:
    b = s["balcony"]
    on = bool(b["enable"])
    f = lambda v: float(v) if on else np.nan  # noqa: E731
    return {"L_mm": float(s["L_mm"]), "E": float(s["E"]), "rho": float(s["rho"]), "Nx": int(s["Nx"]),
            "dy_mm": float(s["dy_mm"]), "diag_pattern": str(s["diag_pattern"]),
            "kx_kN_per_m": float(s["spring"]["kx_kN_per_m"]), "kz_kN_per_m": float(s["spring"]["kz_kN_per_m"]),
            "bottom_x_frac": float(s["bottom_beam"]["x_frac"]),
            "bottom_overhang_mm": float(s["bottom_beam"]["overhang_mm"]),
            "balcony_enable": int(on), "balcony_side": str(b["side"]),
            "balcony_nBeams": int(b["nBeams"]) if on else np.nan,
            "balcony_x_center_frac": f(b["x_center_frac"]), "balcony_dx_mm": f(b["dx_mm"]),
            "balcony_length_mm": f(b["length_mm"]), "nsm_mass_tonne": float(s["nsm"]["total_mass_tonne"])}


def parse_log(path: Path) -> dict:
    """{(ng, attempt): {"reason": str, "detail": str, "sampled": dict}} from the generator's failures.log."""
    out: dict = {}
    lines = path.read_text(encoding="utf-8").splitlines()
    i = 0
    while i < len(lines):
        m = re.match(r"Ng=(\d+) attempt=(\d+) error=(\w+): (.*)$", lines[i])
        if not m:
            i += 1
            continue
        ng, att, _etype, msg = int(m.group(1)), int(m.group(2)), m.group(3), m.group(4)
        assert lines[i + 1].startswith("sampled="), lines[i + 1][:40]
        sampled = json.loads(lines[i + 1][len("sampled="):])
        mm = re.match(r"(No feasible candidate survives MMI scoring for target \w+)", msg)
        if mm:
            reason = mm.group(1)
        elif msg.startswith("selected-mode MAC below"):
            reason = "selected-mode MAC below gate"
        else:
            reason = msg.split(":")[0][:80]
        out[(ng, att)] = {"reason": reason, "detail": msg, "sampled": sampled}
        i += 3
    return out


def _canon(d: dict) -> str:
    return json.dumps(d, sort_keys=True, default=float)


def replay(log: dict) -> pd.DataFrame:
    import s0_generate_population as S0
    import generate_population_dataset_modes4 as gen
    S0.install_patches(Path("unused"), 5500)          # in-process only: the patched sampler and validator
    assert gen.SEED == SEED and tuple(gen.NG_CHOICES) == NG_CHOICES
    ss = np.random.SeedSequence(SEED).spawn(len(NG_CHOICES))
    rngs = {ng: np.random.default_rng(s) for ng, s in zip(NG_CHOICES, ss)}
    rows: list[dict] = []
    sid = 0
    for ng in NG_CHOICES:
        rng, acc, att = rngs[ng], 0, 0
        while acc < TARGET:
            att += 1
            rec = {"Ng": ng, "attempt": att, "sample_id": -1, "status": "", "reason": "", "log_matches_replay": ""}
            try:
                sampled = gen.sample_params_for_ng(ng, rng)
            except Exception as exc:  # noqa: BLE001   (the balcony-fit rule exhausted its tries)
                rec.update(status="rejected", reason=f"sampler: {type(exc).__name__}")
                rows.append(rec)
                continue
            rec.update(flat(sampled))
            if not gen.validate_sampled_params(sampled):
                rec.update(status="rejected", reason="validate_sampled_params (unlogged)")
            elif (ng, att) in log:
                L = log[(ng, att)]
                rec.update(status="rejected", reason=L["reason"], log_matches_replay=_canon(L["sampled"]) == _canon(sampled))
            else:
                rec.update(status="accepted", sample_id=sid)
                sid += 1
                acc += 1
            rows.append(rec)
    df = pd.DataFrame(rows)
    on = df["balcony_enable"] == 1
    df["balcony_nBeams"] = df["balcony_nBeams"].astype(float)
    df["width_mm"] = (df["Ng"] - 1) * df["dy_mm"]
    df["slenderness_L_over_width"] = df["L_mm"] / df["width_mm"]
    df["bay_length_mm"] = df["L_mm"] / df["Nx"]
    assert on.sum() > 0
    return df


def gates_g1_g3(df: pd.DataFrame, log: dict) -> dict:
    g: dict = {}
    summ = pd.read_csv(POP / "summary.csv", float_precision="round_trip", keep_default_na=False, na_values=["nan"])
    acc = df[df["status"] == "accepted"].sort_values("sample_id")
    ok_rows = len(acc) == len(summ) == 5500 and np.array_equal(acc["sample_id"].to_numpy(), summ["sample_id"].to_numpy())
    ok_ng = np.array_equal(acc["Ng"].to_numpy(), summ["Ng"].to_numpy())
    bad = {}
    for c in SUMMARY_COLS:
        a, b = acc[c].to_numpy(), summ[c].to_numpy()
        if c == "balcony_nBeams":
            a = np.nan_to_num(a.astype(float), nan=0.0)      # summary.csv stores 0 for no balcony
        if c in ("diag_pattern", "balcony_side"):
            n = int((a.astype(str) != b.astype(str)).sum())
        else:
            a, b = a.astype(float), b.astype(float)
            n = int((~((a == b) | (np.isnan(a) & np.isnan(b)))).sum())
        bad[c] = n
    # the balcony centre fraction is not in summary.csv: compare with params_json of the sample file
    xc_bad = 0
    sdir = POP / "samples_phase2_bandpass"
    for r in acc.itertuples():
        p = sdir / f"sample_{r.sample_id:04d}_Ng{r.Ng}_phase1_gnn.npz"
        with np.load(p, allow_pickle=False) as d:
            pj = json.loads(str(d["params_json"]))
        ref = pj["balcony"]["x_center_frac"] if pj["balcony"]["enable"] else np.nan
        v = r.balcony_x_center_frac
        if not (v == ref or (np.isnan(v) and np.isnan(ref))):
            xc_bad += 1
    g["G1_accepted_equal_summary"] = {"pass": bool(ok_rows and ok_ng and sum(bad.values()) == 0 and xc_bad == 0),
                                      "n_accepted": int(len(acc)), "mismatches_per_column": bad,
                                      "balcony_x_center_frac_mismatches": xc_bad,
                                      "order_and_Ng_equal": bool(ok_rows and ok_ng)}
    rej = df[df["status"] == "rejected"]
    lg = rej[rej["log_matches_replay"] != ""]
    g["G2_logged_candidates_equal_replay"] = {"pass": bool(len(lg) == len(log) and lg["log_matches_replay"].all()
                                                           and set(zip(lg["Ng"], lg["attempt"])) == set(log)),
                                              "n_logged": len(log), "n_matching": int(lg["log_matches_replay"].sum())}
    ref = pd.read_csv(REPO / "data" / "inputs" / "s1_rejections.csv")
    ref = ref[ref["arm"] == "broadband"]
    want = {(int(r.Ng), r.reason): int(r["count"]) for _, r in ref.iterrows()}
    have = rej.groupby(["Ng", "reason"]).size().to_dict()
    have = {(int(k[0]), k[1]): int(v) for k, v in have.items()}
    g["G3_rejection_counts_equal_s1_rejections"] = {"pass": bool(want == have),
                                                    "archive_total": sum(want.values()), "replay_total": sum(have.values()),
                                                    "unlogged_rejections": int(rej["reason"].str.contains("unlogged").sum()),
                                                    "differences": {f"{k}": [want.get(k, 0), have.get(k, 0)]
                                                                    for k in set(want) | set(have) if want.get(k, 0) != have.get(k, 0)}}
    return g


# ------------------------------------------------------------------------------------------------ Ng = 2 balcony, v2 template
def _v2_worker(task: dict) -> dict:
    """Re-solve one candidate; match against the original and the v2 Ng = 2 balcony templates (s0 gate applied)."""
    import generate_population_dataset_modes4 as gen
    from standalone_mode_matching_mmi import load_reference_mode_library, match_target_modes

    t0 = time.time()
    sampled = task["sampled"]
    libs = {"orig": load_reference_mode_library(TEMPLATE_ORIG, target_names=gen.MODE_NAMES),
            "v2": load_reference_mode_library(TEMPLATE_V2, target_names=gen.MODE_NAMES)}
    out = {"Ng": task["Ng"], "attempt": task["attempt"]}
    try:
        p = gen.build_solver_params(sampled, n_candidate_modes=gen.N_CANDIDATE_MODES)
        sr = gen.run_solver(p, ref_x_fracs=gen.REF_X_FRACS, tol_x=gen.REF_SENSOR_TOL_X)
        kw = dict(candidate_channels=gen._candidate_channels_from_solve(sr, gen.MODE_MATCH_CONFIG.signature_config),
                  candidate_participation=sr.participation, candidate_metadata=gen._candidate_metadata_from_solve(sr))
    except Exception as exc:  # noqa: BLE001
        return {**out, "orig_reason": f"solver: {type(exc).__name__}", "v2_reason": f"solver: {type(exc).__name__}",
                "v2_accepted": False, "v2_idx": "", "v2_mac": "", "seconds": round(time.time() - t0, 2)}
    for key, lib in libs.items():
        try:
            m = match_target_modes(sr.phi_u3_rep, sr.freq_all_hz, lib, gen.MODE_MATCH_CONFIG, **kw)
            mac = np.asarray(m.selected_mac, float)
            if np.any(mac < MAC_GATE):
                reason = "selected-mode MAC below gate"
            else:
                reason = "accepted"
            out[f"{key}_reason"] = reason
            out[f"{key}_idx"] = " ".join(str(int(i)) for i in np.asarray(m.selected_idx, int))
            out[f"{key}_mac"] = " ".join(f"{v:.4f}" for v in mac)
        except ValueError as exc:
            mm = re.match(r"(No feasible candidate survives MMI scoring for target \w+)", str(exc))
            out[f"{key}_reason"] = mm.group(1) if mm else f"ValueError: {str(exc)[:60]}"
            out[f"{key}_idx"] = ""
            out[f"{key}_mac"] = ""
    out["v2_accepted"] = out["v2_reason"] == "accepted"
    out["seconds"] = round(time.time() - t0, 2)
    return out


def run_v2(df: pd.DataFrame, log: dict, workers: int, recompute: bool) -> pd.DataFrame:
    path = OUT / "ng2_balcony_v2_rejected.csv"
    cand = df[(df["Ng"] == 2) & (df["balcony_enable"] == 1) & (df["status"] == "rejected")]
    done = pd.DataFrame()
    if path.exists() and not recompute:
        done = pd.read_csv(path)
    keys_done = set(zip(done["attempt"], )) if len(done) else set()
    todo = [{"Ng": 2, "attempt": int(r.attempt), "sampled": log[(2, int(r.attempt))]["sampled"]}
            for r in cand.itertuples() if (int(r.attempt),) not in keys_done]
    print(f"[v2] {len(cand)} rejected Ng=2 balcony candidates, {len(done)} already done, {len(todo)} to run", flush=True)
    rows = done.to_dict("records") if len(done) else []
    batch = 4 * max(1, workers) * 3
    for i in range(0, len(todo), batch):
        chunk = todo[i:i + batch]
        with ProcessPoolExecutor(max_workers=workers) as ex:          # a fresh pool per batch (README, Running notes)
            res = list(ex.map(_v2_worker, chunk, chunksize=1))
        rows.extend(res)
        pd.DataFrame(rows).sort_values("attempt").to_csv(path, index=False)
        print(f"[v2] {len(rows)}/{len(cand)}", flush=True)
    return pd.DataFrame(rows).sort_values("attempt").reset_index(drop=True)


# ------------------------------------------------------------------------------------------------ statistics
def _ks_levels(values: np.ndarray, masks: np.ndarray) -> np.ndarray:
    """KS statistic of each row-mask (subset of `values`) against all `values`; ties handled by distinct levels."""
    _, inv = np.unique(values, return_inverse=True)
    k = inv.max() + 1
    Fp = np.cumsum(np.bincount(inv, minlength=k)) / len(values)
    out = np.empty(len(masks))
    for i, m in enumerate(masks):
        Fs = np.cumsum(np.bincount(inv[m], minlength=k)) / m.sum()
        out[i] = np.max(np.abs(Fs - Fp))
    return out


def _tv_levels(codes: np.ndarray, masks: np.ndarray) -> np.ndarray:
    k = codes.max() + 1
    pp = np.bincount(codes, minlength=k) / len(codes)
    out = np.empty(len(masks))
    for i, m in enumerate(masks):
        out[i] = 0.5 * np.abs(np.bincount(codes[m], minlength=k) / m.sum() - pp).sum()
    return out


def perm_masks(n: int, n_ret: int, B: int, rng: np.random.Generator) -> np.ndarray:
    ms = np.zeros((B, n), dtype=bool)
    for i in range(B):
        ms[i, rng.choice(n, n_ret, replace=False)] = True
    return ms


def marginals(df: pd.DataFrame, B: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(PERM_SEED)
    rows, crows = [], []
    for ng in NG_CHOICES:
        d = df[df["Ng"] == ng]
        for name in CONT + ORDINAL + NOMINAL + DERIVED:
            kind = ("sampled_continuous" if name in CONT else "sampled_ordinal" if name in ORDINAL
                    else "sampled_nominal" if name in NOMINAL else "derived")
            dd = d[d["balcony_enable"] == 1] if name in BALCONY_ONLY else d
            ret = (dd["status"] == "accepted").to_numpy()
            n_prop, n_ret = len(dd), int(ret.sum())
            r = {"Ng": ng, "param": name, "kind": kind, "population": "balcony decks only" if name in BALCONY_ONLY else "all",
                 "n_proposal": n_prop, "n_retained": n_ret, "n_rejected": n_prop - n_ret,
                 "acceptance_rate": n_ret / n_prop}
            if kind == "sampled_nominal":
                codes = pd.factorize(dd[name].astype(str), sort=True)
                code, levels = codes[0], list(codes[1])
                obs = float(_tv_levels(code, ret[None, :])[0])
                null = _tv_levels(code, perm_masks(n_prop, n_ret, B, rng))
                r.update(stat_type="TV", ks_stat_ret_vs_prop=obs, p_perm_ret_vs_prop=(1 + (null >= obs).sum()) / (B + 1),
                         perm_null_95pct=float(np.quantile(null, 0.95)))
                ct = np.array([[np.sum((code == j) & ret), np.sum((code == j) & ~ret)] for j in range(len(levels))])
                chi2 = stats.chi2_contingency(ct[ct.sum(1) > 0])
                r.update(ks_stat_ret_vs_rej=np.nan, ks_p_ret_vs_rej=float(chi2.pvalue))   # chi-square p for nominal
                for j, lv in enumerate(levels):
                    crows.append({"Ng": ng, "param": name, "level": lv, "n_proposal": int((code == j).sum()),
                                  "n_retained": int(((code == j) & ret).sum()),
                                  "share_proposal": float((code == j).mean()), "share_retained": float(((code == j) & ret).sum() / n_ret),
                                  "acceptance_rate": float(((code == j) & ret).sum() / max(1, (code == j).sum()))})
            else:
                x = dd[name].to_numpy(float)
                obs = float(_ks_levels(x, ret[None, :])[0])
                ref = stats.ks_2samp(x[ret], x).statistic
                assert abs(obs - ref) < 1e-12, (ng, name, obs, ref)
                null = _ks_levels(x, perm_masks(n_prop, n_ret, B, rng))
                ks2 = stats.ks_2samp(x[ret], x[~ret])
                r.update(stat_type="KS", ks_stat_ret_vs_prop=obs, p_perm_ret_vs_prop=(1 + (null >= obs).sum()) / (B + 1),
                         perm_null_95pct=float(np.quantile(null, 0.95)),
                         ks_stat_ret_vs_rej=float(ks2.statistic), ks_p_ret_vs_rej=float(ks2.pvalue))
                for tag, v in (("prop", x), ("ret", x[ret])):
                    r[f"mean_{tag}"] = float(v.mean())
                    r[f"sd_{tag}"] = float(v.std(ddof=1))
                    for q in (5, 25, 50, 75, 95):
                        r[f"q{q:02d}_{tag}"] = float(np.percentile(v, q))
                r["mean_shift_in_sd"] = (r["mean_ret"] - r["mean_prop"]) / r["sd_prop"]
                rank = stats.rankdata(x, method="average")
                bins = np.minimum(9, ((rank - 0.5) / n_prop * 10).astype(int))
                accs = [float(ret[bins == b].mean()) if (bins == b).any() else np.nan for b in range(10)]
                for b, a in enumerate(accs):
                    r[f"acc_decile{b + 1:02d}"] = a
                r["acc_decile_range"] = float(np.nanmax(accs) - np.nanmin(accs))
            rows.append(r)
    return pd.DataFrame(rows), pd.DataFrame(crows)


def correlations(df: pd.DataFrame, B: int) -> pd.DataFrame:
    rng = np.random.default_rng(PERM_SEED + 1)
    rows = []
    for ng in NG_CHOICES:
        d = df[df["Ng"] == ng].reset_index(drop=True)
        X = d[CORR_PARAMS].astype(float)
        ret = (d["status"] == "accepted").to_numpy()
        cp = X.corr(method="spearman", min_periods=20)
        cr = X[ret].corr(method="spearman", min_periods=20)
        nulls = []
        for _ in range(B):
            m = np.zeros(len(d), bool)
            m[rng.choice(len(d), int(ret.sum()), replace=False)] = True
            nulls.append((X[m].corr(method="spearman", min_periods=20) - cp).to_numpy())
        sd = np.nanstd(np.stack(nulls), axis=0, ddof=1)
        for i, a in enumerate(CORR_PARAMS):
            for j in range(i + 1, len(CORR_PARAMS)):
                b = CORR_PARAMS[j]
                pa = ~(X[a].isna() | X[b].isna())
                rho_p, rho_r = cp.loc[a, b], cr.loc[a, b]
                rows.append({"Ng": ng, "param_a": a, "param_b": b, "n_pairs_proposal": int(pa.sum()),
                             "n_pairs_retained": int((pa.to_numpy() & ret).sum()), "rho_proposal": rho_p, "rho_retained": rho_r,
                             "delta": rho_r - rho_p, "abs_delta": abs(rho_r - rho_p), "null_sd_delta": sd[i, j],
                             "z_delta": (rho_r - rho_p) / sd[i, j] if sd[i, j] > 0 else np.nan})
    return pd.DataFrame(rows)


def rejection_rates(df: pd.DataFrame, v2: pd.DataFrame | None, labels_v2: pd.DataFrame) -> pd.DataFrame:
    rows = []

    def add(ng, group, d, note=""):
        rej = d[d["status"] == "rejected"]
        r = {"Ng": ng, "group": group, "attempts": len(d), "accepted": int((d["status"] == "accepted").sum()),
             "rejected": len(rej), "acceptance_rate": float((d["status"] == "accepted").mean()),
             "rejection_rate": float((d["status"] == "rejected").mean()), "note": note}
        for k, v in rej["reason"].value_counts().items():
            r[k] = int(v)
        rows.append(r)

    for ng in NG_CHOICES:
        d = df[df["Ng"] == ng]
        add(ng, "all", d)
        add(ng, "balcony", d[d["balcony_enable"] == 1])
        add(ng, "no balcony", d[d["balcony_enable"] == 0])
    add("all", "all", df)
    if v2 is not None and len(v2):
        d = df[(df["Ng"] == 2) & (df["balcony_enable"] == 1)]
        n_new = int(v2["v2_accepted"].sum())
        n_acc_ok = int((labels_v2["v2_status"] == "ok").sum())
        n_acc = int((d["status"] == "accepted").sum())
        r = {"Ng": 2, "group": "balcony, v2 template (what-if)", "attempts": len(d), "accepted": n_acc_ok + n_new,
             "rejected": len(d) - n_acc_ok - n_new, "acceptance_rate": (n_acc_ok + n_new) / len(d),
             "rejection_rate": 1 - (n_acc_ok + n_new) / len(d),
             "note": f"{n_acc_ok} of the {n_acc} accepted pass v2 (T23 index.csv); {n_new} of {len(v2)} rejected would pass"}
        for k, v in v2.loc[~v2["v2_accepted"], "v2_reason"].value_counts().items():
            r[k] = int(v)
        rows.append(r)
        d2 = df[df["Ng"] == 2]
        add_n = n_new
        r2 = {"Ng": 2, "group": "all, v2 template (what-if)", "attempts": len(d2), "accepted": TARGET + add_n,
              "rejected": len(d2) - TARGET - add_n, "acceptance_rate": (TARGET + add_n) / len(d2),
              "rejection_rate": 1 - (TARGET + add_n) / len(d2),
              "note": "the same candidate stream; the quota would be reached earlier, so it is a different population"}
        rows.append(r2)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------ figure
def figure(marg: pd.DataFrame, corr: pd.DataFrame, path: Path) -> None:
    import matplotlib.pyplot as plt
    cols = ["#2a78d6", "#eb6834", "#1baf7a", "#4a3aa7"]
    fig, axs = plt.subplots(2, 4, figsize=(15.5, 7.4), constrained_layout=True)
    for k, ng in enumerate(NG_CHOICES):
        ax = axs[0, k]
        m = marg[(marg["Ng"] == ng) & (marg["kind"] == "sampled_continuous")].sort_values("ks_stat_ret_vs_prop", ascending=False).head(3)
        for c, r in zip(cols, m.itertuples()):
            y = [getattr(r, f"acc_decile{b:02d}") for b in range(1, 11)]
            ax.plot(np.arange(5, 100, 10), y, "-o", color=c, ms=4, lw=1.4,
                    label=f"{r.param} (KS {r.ks_stat_ret_vs_prop:.3f}, p={r.p_perm_ret_vs_prop:.3g})")
            ax.axhline(r.acceptance_rate, color=c, ls=":", lw=0.9)      # that parameter's own overall rate (balcony decks only for the balcony ones)
        ax.set_title(f"Ng = {ng}: acceptance rate by decile of the proposal", fontsize=9)
        ax.set_xlabel("position in the proposal distribution (percentile)")
        if k == 0:
            ax.set_ylabel("acceptance rate")
        ax.set_ylim(0.0, 1.02)
        ax.legend(fontsize=6.5, loc="lower left", frameon=False)
        ax.grid(color="#d4d4d0", lw=0.6)
        ax2 = axs[1, k]
        c = corr[corr["Ng"] == ng]
        ax2.scatter(c["rho_proposal"], c["rho_retained"], s=10, color="#52514e", alpha=0.6)
        lim = np.nanmax(np.abs(c[["rho_proposal", "rho_retained"]].to_numpy())) * 1.08
        ax2.plot([-lim, lim], [-lim, lim], color="#0b0b0b", lw=0.8)
        top = c.sort_values("abs_delta", ascending=False).head(3)
        ax2.scatter(top["rho_proposal"], top["rho_retained"], s=28, color="#e34948")
        for r in top.itertuples():
            ax2.annotate(f"{r.param_a}\n{r.param_b}  d={r.delta:+.3f}", (r.rho_proposal, r.rho_retained), fontsize=5.8,
                         xytext=(4, -4 if r.delta < 0 else 6), textcoords="offset points")
        ax2.set_xlabel("Spearman rho, proposal")
        if k == 0:
            ax2.set_ylabel("Spearman rho, retained")
        ax2.set_title(f"Ng = {ng}: pairwise correlation shift", fontsize=9)
        ax2.grid(color="#d4d4d0", lw=0.6)
    fig.suptitle("EC-18: what the admission rule does to the proposed structure parameters "
                 "(top: three parameters with the largest KS; bottom: every pair, retained vs proposed rho)", fontsize=10)
    fig.savefig(path.with_suffix(".png"), dpi=200)
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)


# ------------------------------------------------------------------------------------------------ main
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--workers", type=int, default=4, help="processes for the v2 re-match (at most 4)")
    ap.add_argument("--perm", type=int, default=2000, help="permutations for the KS / TV p-values")
    ap.add_argument("--corr-perm", type=int, default=300, help="random subsets for the correlation-shift null")
    ap.add_argument("--skip-v2", action="store_true")
    ap.add_argument("--recompute-v2", action="store_true")
    a = ap.parse_args()
    workers = min(4, max(1, a.workers))
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    log = parse_log(POP / "failures.log")
    print(f"[log] {len(log)} rejected attempts in failures.log", flush=True)
    df = replay(log)
    gates = gates_g1_g3(df, log)
    for k, v in gates.items():
        print(f"[gate] {k}: {'PASS' if v['pass'] else 'FAIL'}  {json.dumps({kk: vv for kk, vv in v.items() if kk != 'pass'})[:300]}", flush=True)
    (OUT / "gates.json").write_text(json.dumps(gates, indent=2, default=str), encoding="utf-8")
    if not all(v["pass"] for v in gates.values()):
        print("[gate] FAILED - no statistics written", flush=True)
        return 1

    v2 = None
    labels_v2 = pd.read_csv(REPO / "data" / "labels_v2" / "index.csv")
    labels_v2 = labels_v2[labels_v2["source"] == "population"]
    if not a.skip_v2:
        v2 = run_v2(df, log, workers, a.recompute_v2)
        logged = df[(df["Ng"] == 2) & (df["balcony_enable"] == 1) & (df["status"] == "rejected")].set_index("attempt")["reason"]
        same = int(sum(logged.loc[int(r.attempt)] == r.orig_reason for r in v2.itertuples()))
        gates["G4_original_template_reproduces_logged_reason"] = {"pass": bool(same == len(v2) == len(logged)),
                                                                  "n_candidates": len(v2), "n_same_reason": same}
        print(f"[gate] G4: {'PASS' if gates['G4_original_template_reproduces_logged_reason']['pass'] else 'FAIL'} "
              f"({same}/{len(v2)})", flush=True)
        (OUT / "gates.json").write_text(json.dumps(gates, indent=2, default=str), encoding="utf-8")
        if not gates["G4_original_template_reproduces_logged_reason"]["pass"]:
            print("[gate] G4 FAILED - the v2 what-if is not written", flush=True)
            v2 = None

    # candidates table
    cand = df.copy()
    cand["v2_template_status"] = ""
    if v2 is not None:
        ok = set(labels_v2.loc[labels_v2["v2_status"] == "ok", "sample_index"].astype(int))
        m_acc = (cand["Ng"] == 2) & (cand["balcony_enable"] == 1) & (cand["status"] == "accepted")
        cand.loc[m_acc, "v2_template_status"] = np.where(cand.loc[m_acc, "sample_id"].isin(ok), "accepted", "not in labels_v2 ok")
        vv = v2.set_index("attempt")
        m_rej = (cand["Ng"] == 2) & (cand["balcony_enable"] == 1) & (cand["status"] == "rejected")
        cand.loc[m_rej, "v2_template_status"] = [("accepted" if vv.loc[int(t), "v2_accepted"] else str(vv.loc[int(t), "v2_reason"]))
                                                  for t in cand.loc[m_rej, "attempt"]]
    cols = ["Ng", "attempt", "status", "reason", "sample_id"] + SAMPLED + DERIVED + ["v2_template_status"]
    cand[cols].to_csv(OUT / "candidates.csv.gz", index=False, compression="gzip", float_format="%.17g")

    marg, cat = marginals(df, a.perm)
    marg.to_csv(OUT / "marginals.csv", index=False)
    cat.to_csv(OUT / "marginals_categorical.csv", index=False)
    corr = correlations(df, a.corr_perm)
    corr.to_csv(OUT / "correlations.csv", index=False)
    rr = rejection_rates(df, v2, labels_v2)
    rr.to_csv(OUT / "rejection_rates.csv", index=False)
    figure(marg, corr, OUT / "fig_ec18_admission")

    # headline numbers
    summ = {"gates": {k: v["pass"] for k, v in gates.items()},
            "acceptance_by_Ng": {int(r.Ng): {"attempts": int(r.attempts), "accepted": int(r.accepted), "rejected": int(r.rejected),
                                             "acceptance_rate": round(r.acceptance_rate, 4)}
                                 for r in rr[(rr["group"] == "all") & (rr["Ng"] != "all")].itertuples()},
            "ng2_balcony_vs_nobalcony": {g: round(float(rr[(rr["Ng"] == 2) & (rr["group"] == g)]["acceptance_rate"].iloc[0]), 4)
                                         for g in ("balcony", "no balcony")}}
    if v2 is not None:
        summ["v2_what_if"] = {"rejected_ng2_balcony": len(v2), "would_pass_v2": int(v2["v2_accepted"].sum()),
                              "ng2_balcony_acceptance_orig": round(float(rr[(rr["Ng"] == 2) & (rr["group"] == "balcony")]["acceptance_rate"].iloc[0]), 4),
                              "ng2_balcony_acceptance_v2": round(float(rr[rr["group"] == "balcony, v2 template (what-if)"]["acceptance_rate"].iloc[0]), 4),
                              "ng2_all_acceptance_orig": round(float(rr[(rr["Ng"] == 2) & (rr["group"] == "all")]["acceptance_rate"].iloc[0]), 4),
                              "ng2_all_acceptance_v2": round(float(rr[rr["group"] == "all, v2 template (what-if)"]["acceptance_rate"].iloc[0]), 4)}
    summ["top_ks_ret_vs_prop"] = {int(ng): marg[marg["Ng"] == ng].sort_values("ks_stat_ret_vs_prop", ascending=False).head(6)[
        ["param", "ks_stat_ret_vs_prop", "p_perm_ret_vs_prop", "ks_stat_ret_vs_rej", "mean_shift_in_sd", "acc_decile_range"]].round(4).to_dict("records")
        for ng in NG_CHOICES}
    summ["top_corr_shift"] = {int(ng): corr[corr["Ng"] == ng].sort_values("abs_delta", ascending=False).head(5)[
        ["param_a", "param_b", "rho_proposal", "rho_retained", "delta", "z_delta"]].round(4).to_dict("records") for ng in NG_CHOICES}
    summ["seconds"] = round(time.time() - t0, 1)
    (OUT / "summary.json").write_text(json.dumps(summ, indent=2, default=str), encoding="utf-8")
    print(json.dumps(summ, indent=1, default=str)[:6000], flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
