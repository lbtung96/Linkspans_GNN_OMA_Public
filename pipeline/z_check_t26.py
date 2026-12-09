"""T26 sealed in-range set: gates, README and read-only seal.  NO network is loaded, nothing is predicted or scored.

    python tools/run_stage.py pipeline/z_gen_unseen.py --run t26 --workers 4     # builds data/T26_sealed_in
    python tools/run_stage.py pipeline/z_check_t26.py --seal                       # gates, README, read-only
    mock:  z_gen_unseen.py --run t26 --root data/T26_sealed_in_mock --per-ng 2 --workers 4
           z_check_t26.py --root data/T26_sealed_in_mock --per-ng 2 --results <scratch folder>

The gates are T24's (`z_check_t24.check_set`, in-range branch), applied to the new set, plus the seed gate and the
no-overlap gate against every set the T24 check covered and against T24 itself:
  files      500 samples listed in test.txt, 125 per Ng, MANIFEST.tsv matches the files
  loading    EdgeGAT dataset under label_set "orig" and "v2": node 400-d, edge 802-d (+ 800-d), labels identical
  labels     y_freq = float32(matched freq), |signed| = abs, every selected MAC >= 0.85, templates as designed
             (Ng = 2 balcony -> v2 template), cell test in every slot, record seed fields as designed
  records    first 3 structures per Ng re-simulated in memory (h_common.resimulate_payload), 1e-5
  ranges     every sampled parameter inside the training range
  new        no structure key (SHA-256 of params_json) shared with the population, T5 fresh_test,
             T5 fresh_test_paperexc, T24_unseen_in, T24_unseen_out (or inside the set itself)
  seeds      the two bases are used by no other module of the repository (grep over *.py) and are not one of the
             bases registered in DATA.md when this set was built (REGISTERED_BASES)
With --seal the stage marks every file of the set read-only and verifies it.  Writes results/T26_sealed/
gates.json, parameter_ranges.csv and README.md.
"""

from __future__ import annotations

import argparse
import json
import os
import stat
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

import z_common as Z
import z_gen_unseen as G
import z_check_t24 as C24

REGISTERED_BASES = {20261300, 20261301, 20261302, 20261303, 20261320, 20261321, 20261340, 20261401, 20261402}
OWN_FILES = {"z_common.py", "z_gen_unseen.py", "z_check_t26.py"}


def seed_gate(spec: dict) -> dict:
    bases = {"param_seed": spec["param_seed"], "rec_base": spec["rec_base"]}
    own = set(bases.values())
    used = {}
    for p in list(Z.REPO.glob("*.py")) + list(Z.REPO.glob("pipeline/*.py")) + list(Z.REPO.glob("tools/*.py")):
        if p.name in OWN_FILES:
            continue
        txt = p.read_text(encoding="utf-8", errors="replace")
        for b in own:
            if str(b) in txt:
                used.setdefault(b, []).append(p.name)
    clash_reg = sorted(b for b in own if b in REGISTERED_BASES)
    return {"pass": not used and not clash_reg and spec["param_seed"] != spec["rec_base"],
            "param_seed": spec["param_seed"], "rec_base": spec["rec_base"],
            "used_elsewhere": used, "in_known_registry": clash_reg,
            "note": "20261401/20261402 are the EC-18 permutation / bootstrap seeds; 20261340 the EC-29 layouts"}


def reference_keys(extra: dict) -> tuple[dict, dict]:
    keys: dict = {}
    counts = {}
    folders = dict(Z.RELABEL_SOURCES)
    folders["T5/fresh_test_paperexc"] = Z.DATA / "T5" / "fresh_test_paperexc" / "samples_phase2_bandpass"
    for name, folder in folders.items():
        n = 0
        for f in sorted(Path(folder).glob("sample_*_phase1_gnn.npz")):
            with np.load(f, allow_pickle=False) as d:
                keys.setdefault(Z.params_key(d["params_json"]), f"{name}/{f.name}")
            n += 1
        counts[name] = n
    for name, root in (("T24_unseen_in", Z.T24_IN), ("T24_unseen_out", Z.T24_OUT)):
        n = 0
        for f in sorted((root / "samples").glob("*.npz")):
            with np.load(f, allow_pickle=False) as d:
                keys.setdefault(Z.params_key(d["params_json"]), f"{name}/{f.name}")
            n += 1
        counts[name] = n
    return keys, counts


def seal(root: Path) -> dict:
    n = 0
    for p in sorted(root.rglob("*")):
        if p.is_file():
            if os.access(p, os.W_OK):
                os.chmod(p, stat.S_IREAD)
            n += 1
    writable = [p.name for p in root.rglob("*") if p.is_file() and os.access(p, os.W_OK)]
    return {"pass": not writable, "n_files": n, "writable_after": writable[:5]}


def write_readme(res: dict, root_label: str, out_dir: Path) -> None:
    g = res["gates"]
    cand = res.get("candidates", {})
    rows = [("500 files, 125 per Ng, MANIFEST matches", g["files"]["pass"]),
            ("loading (EdgeGAT dataset, label sets orig = v2, node 400-d, edge 800-d / 802-d)", g["loading"]["pass"]),
            (f"labels (y_freq float32, abs = \\|signed\\|, min selected MAC {g['labels']['min_selected_mac']:.4f}, "
             "templates as designed, cell test)", g["labels"]["pass"]),
            (f"records re-simulated ({g['records']['n_resimulated']}), max abs diff "
             f"{max(g['records']['max_abs_diff'].values()):.1e}, tol 1e-5", g["records"]["pass"]),
            ("no structure shared with the population, T5 fresh_test(_paperexc), T24_unseen_in, T24_unseen_out",
             g["new_structures"]["pass"]),
            ("every parameter inside the training ranges", g["ranges"]["pass"]),
            ("seed bases unused elsewhere in the repository", res["seed_gate"]["pass"])]
    if "seal" in res:
        rows.append(("every file read-only", res["seal"]["pass"]))
    acc = cand.get("acceptance_by_ng_within_gen_main_draws", {})
    lines = [
        "# T26 - second sealed in-range test set (SEALED)", "",
        f"Built {res['built_utc']} by `pipeline/z_gen_unseen.py --run t26`; gates by `pipeline/z_check_t26.py`. "
        f"Data: `{root_label}` (gitignored; `MANIFEST.tsv`, DATA.md).", "",
        "> **SEALED: no network has been loaded on it and no prediction or score computed on it. To be scored once, "
        "after the recommended configuration (model and edge input) is fixed.** Do not use it for model selection, "
        "tuning or intermediate checks.", "",
        "## Why", "",
        "`T24_unseen_in` was scored more than once (2026-11-28 main network, 2026-11-30 architecture comparison), so "
        "it is an ordinary test set from 2026-12-01. T26 is a new in-range set of the same recipe, generated before "
        "the final model and edge input are chosen.", "",
        "## What it is", "",
        "The T24 `in` recipe (`results/T24_unseen_test/README.md`) with new seed bases: 500 new structures, 125 per "
        "Ng 2-5, training ranges, production generator functions with the population's s0 patches (Ng >= 3 spacing "
        "up to 3000 mm, every selected MAC >= 0.85), Ng = 2 balcony decks matched against "
        "`ref_modes_Ng2_Balcony_v2.npz` (v2 labels, label-set `orig` and `v2` read the same values), one own "
        "excitation record per structure (white uncorrelated support acceleration, 60 s, all 15 FE modes, "
        "1.5-20 Hz bandpass).", "",
        "| | |", "|---|---|",
        f"| structure parameters | `SeedSequence({res['param_seed']}).spawn(4)`, one stream per Ng, gen.main's draw order |",
        f"| records | `SeedSequence([{res['rec_base']}, idx])`, idx 0-499 (Ng 2 -> 0-124, 3 -> 125-249, 4 -> 250-374, 5 -> 375-499) |",
        "| files | `samples/t26in_<idx>_Ng<ng>_phase1_gnn.npz`, `test.txt`, `summary.csv`, `candidates.csv`, "
        "`chosen.json`, `generation_config.json`, `MANIFEST.tsv` |",
        f"| balcony decks at Ng = 2 | {g['labels']['ng2_balcony']} of 125 |",
        f"| T2 above B2 | {g['labels']['t2_above_b2']} of {g['labels']['n']} |"]
    if acc:
        lines.append("| in-range acceptance (candidates up to the last kept one) | " +
                     ", ".join(f"Ng {k} {v['rate']:.2f}" for k, v in sorted(acc.items())) + " |")
    lines += ["", "The caveat of T24 applies: the population's Ng = 2 balcony decks passed the MAC gate against the "
              "original template, these against v2 (EC-18).", "",
              "## Gates (`gates.json`)", "", "| gate | pass |", "|---|---|"]
    lines += [f"| {t} | {'yes' if ok else '**NO**'} |" for t, ok in rows]
    lines += ["", f"Overall: **{'pass' if res['pass'] else 'FAIL'}**. Generation wall time "
              f"{res.get('generation_seconds', float('nan')):.0f} s (pass 1 {res.get('pass1_seconds', float('nan')):.0f} s), "
              f"gates {res['seconds']:.0f} s.", ""]
    (out_dir / "README.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", default=None)
    ap.add_argument("--per-ng", type=int, default=Z.T24_PER_NG)
    ap.add_argument("--results", default=None)
    ap.add_argument("--seal", action="store_true", help="mark every file of the set read-only (after the gates pass)")
    a = ap.parse_args()
    t0 = time.time()
    spec = G.SETS["t26"]
    if a.root:
        spec["root"] = Path(a.root).resolve()
    root = spec["root"]
    out_dir = Path(a.results).resolve() if a.results else Z.T26_RESULTS
    out_dir.mkdir(parents=True, exist_ok=True)
    if not (root / "test.txt").exists():
        raise SystemExit(f"{root} has no test.txt: run z_gen_unseen.py --run t26 first")

    sg = seed_gate(spec)
    print(f"[seed gate] {sg['pass']}  {sg['used_elsewhere']}", flush=True)
    keys, counts = reference_keys({})
    print(f"[reference keys] {len(keys)} structures in {counts}", flush=True)
    n_ref = len(keys)
    gates, rows = C24.check_set("t26", keys, n_expected=4 * a.per_ng, per_ng_expected=a.per_ng)
    print("[gates] " + "  ".join(f"{k} {v['pass']}" for k, v in gates.items() if isinstance(v, dict)), flush=True)

    ranges = []
    for ng in G.NG_VALUES:
        rr = [r for r in rows if r["Ng"] == ng]
        for prm in G.OUT_PARAMS:
            vals = np.array([r[prm] for r in rr], float)
            vals = vals[np.isfinite(vals)]
            lo, hi = G.in_ranges(ng)[prm]
            ranges.append({"set": "t26", "Ng": ng, "param": prm, "train_lo": lo, "train_hi": hi, "n": int(vals.size),
                           "min": float(vals.min()) if vals.size else np.nan,
                           "max": float(vals.max()) if vals.size else np.nan})
    Z.write_csv(out_dir / "parameter_ranges.csv", ranges)

    cand = {}
    f = root / "candidates.csv"
    if f.exists():
        cr = Z.read_csv(f)
        by = {}
        for r in cr:
            if r.get("within_gen_main") in ("True", True):
                by.setdefault(r["ng"], [0, 0])
                by[r["ng"]][0] += 1
                by[r["ng"]][1] += int(r["accepted"] == "True")
        cand = {"n_candidates": len(cr), "n_accepted": sum(r["accepted"] == "True" for r in cr),
                "acceptance_by_ng_within_gen_main_draws": {k: {"candidates": x, "accepted": y,
                                                               "rate": round(y / x, 3)} for k, (x, y) in sorted(by.items())}}
    cfg = json.loads((root / "generation_config.json").read_text("utf-8"))
    res = {"set": "T26_sealed_in", "root": root.as_posix(), "param_seed": spec["param_seed"],
           "rec_base": spec["rec_base"], "built_utc": cfg.get("finished_utc"),
           "generation_seconds": cfg.get("seconds"), "pass1_seconds": cfg.get("pass1_seconds"),
           "reference_counts": counts, "n_reference_keys": n_ref, "seed_gate": sg, "gates": gates,
           "candidates": cand}
    res["pass"] = bool(sg["pass"] and gates["pass"])
    if a.seal and res["pass"]:
        res["seal"] = seal(root)
        res["pass"] = bool(res["pass"] and res["seal"]["pass"])
        print(f"[seal] {res['seal']}", flush=True)
    res["seconds"] = round(time.time() - t0, 1)
    res["checked_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    res["note"] = ("SEALED: no network was loaded and no prediction or score computed on this set; to be scored once "
                   "after the recommended configuration is fixed.")
    Z.write_json(out_dir / "gates.json", res)
    write_readme(res, "data/T26_sealed_in" if not a.root else str(root), out_dir)
    print(json.dumps({"pass": res["pass"], "seconds": res["seconds"]}))
    return 0 if res["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
