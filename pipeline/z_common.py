"""T23 (Ng = 2 balcony relabel, variant R1) and T24 (sealed unseen test sets): shared paths, seeds and checks.

Every z_*.py script imports this.  Run from the repository root through tools/run_stage.py.

T23.  `ref_modes_Ng2_Balcony.npz` (the template every Ng = 2 balcony deck was matched against) has
`ref_mode_indices_0based = [2, 3, 4, 5]`: its "B2" column (template mode 4, 4.83 Hz) is a torsion of the
balcony tip and its "T2" column (mode 5, 6.04 Hz) the span bending mode.  The span torsion is template mode 8
(9.65 Hz).  `ref_modes_Ng2_Balcony_v2.npz` is the same file with indices [2, 3, 5, 8] (and every field that
depends on them, see z_relabel.build_template_v2).  The 568 Ng = 2 balcony structures of the population and
the 51 of T5's fresh_test are re-solved and re-matched against v2 (R1: full re-match); the labels are written
to data/labels_v2/ and applied at load time by label_sets.py.  The stored sets are never rewritten.

T24.  Two sealed synthetic test sets of new structures (z_gen_unseen.py):
  data/T24_unseen_in    125 per Ng (2..5), parameters inside the training ranges (generator seed 20261300),
                        records SeedSequence([20261301, idx])
  data/T24_unseen_out   125 per Ng, one key parameter per structure in a band beyond the training range
                        (seed 20261302), records SeedSequence([20261303, idx])
Both are scored once, after the protocol is frozen.
"""

from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import fr_common as C  # noqa: E402  (puts REPO and pipeline/ on sys.path)

REPO = C.REPO
DATA = C.DATA
RESULTS = REPO / "results"

# ---------------------------------------------------------------- T23
TEMPLATE_ORIG = REPO / "ref_modes_Ng2_Balcony.npz"
TEMPLATE_V2 = REPO / "ref_modes_Ng2_Balcony_v2.npz"
TEMPLATE_ORIG_SHA256 = "b12717344200bc8522de2632bda79810593638076d4b7856588575274a6a5c2c"
V2_REF_IDX = (2, 3, 5, 8)          # template modes: B1, T1, B2 (span bending), T2 (span torsion)
ORIG_REF_IDX = (2, 3, 4, 5)
LABELS_V2 = DATA / "labels_v2"
T23_RESULTS = RESULTS / "T23_relabel_ng2"
MODES = ("B1", "T1", "B2", "T2")

# the stored sets whose Ng = 2 balcony structures are relabelled (source name -> sample folder)
RELABEL_SOURCES = {
    "population": C.POP_BROADBAND,
    "fresh_test": DATA / "T5" / "fresh_test" / "samples_phase2_bandpass",
}

# every stored set of population or fresh_test structures: the loader override must cover all of them
SCAN_SETS = {
    "population": C.POP_BROADBAND,
    "T11/trainval_varexc": DATA / "T11" / "trainval_varexc" / "samples",
    "T11/paper_varexc": DATA / "T11" / "paper_varexc" / "samples",
    "T13/rec1": DATA / "T13" / "rec1" / "samples",
    "T13/rec2": DATA / "T13" / "rec2" / "samples",
    "T13/rec3": DATA / "T13" / "rec3" / "samples",
    "T13/trainval_N2000": DATA / "T13" / "trainval_N2000" / "samples",
    "T13/trainval_T120": DATA / "T13" / "trainval_T120" / "samples",
    "T13/paper_varexc_T120": DATA / "T13" / "paper_varexc_T120" / "samples",
    "T17/rec1_N2000": DATA / "T17" / "rec1_N2000" / "samples",
    "T17/rec2_N2000": DATA / "T17" / "rec2_N2000" / "samples",
    "T17/rec3_N2000": DATA / "T17" / "rec3_N2000" / "samples",
    "T5/fresh_test": DATA / "T5" / "fresh_test" / "samples_phase2_bandpass",
    "T5/fresh_test_paperexc": DATA / "T5" / "fresh_test_paperexc" / "samples_phase2_bandpass",
}
for _p in sorted((DATA / "T22").glob("*/samples")):
    SCAN_SETS[f"T22/{_p.parent.name}"] = _p

# ---------------------------------------------------------------- T24
T24_IN = DATA / "T24_unseen_in"
T24_OUT = DATA / "T24_unseen_out"
T24_RESULTS = RESULTS / "T24_unseen_test"
T24_IN_PARAM_SEED = 20261300
T24_IN_REC_BASE = 20261301
T24_OUT_PARAM_SEED = 20261302
T24_OUT_REC_BASE = 20261303
T24_PER_NG = 125
T24_PREFIX = {"in": "t24in", "out": "t24out", "t26": "t26in"}

# ---------------------------------------------------------------- T26 (second sealed in-range set, 2026-12-01)
# Same recipe as T24 `in` (z_gen_unseen.py --run t26): 125 per Ng 2-5, in-range, v2 labels, one own record each;
# new generator and record seed bases.  20261401 / 20261402 are taken (d_ec18_* permutation / bootstrap seeds).
T26_IN = DATA / "T26_sealed_in"
T26_RESULTS = RESULTS / "T26_sealed"
T26_PARAM_SEED = 20261410
T26_REC_BASE = 20261411

# ---------------------------------------------------------------- the cell test
XF = np.array([0.05 * k for k in range(1, 21)])
TI_TORSION = 0.5      # torsion index above which a mode is a torsion mode
SPAN_SECOND = 0.4     # span-energy share above which a mode is second order (B2 / T2)
EXPECTED_CELL = {"B1": (False, False), "T1": (True, False), "B2": (False, True), "T2": (True, True)}


def mode_features(phi_sensor: np.ndarray, ng: int) -> tuple[np.ndarray, np.ndarray]:
    """Torsion index TI and span-energy share of each column of a sensor-domain shape (Ng*20 rows, girder-major).

    TI = energy of the part antisymmetric across the deck width / total.  The profile along x is the girder
    mean (bending, TI <= 0.5) or half the outer-girder difference (torsion); span share = profile energy at
    x <= 0.5 L / total (first-order modes of these decks live on the cantilever end, x > 0.5 L)."""
    P = np.asarray(phi_sensor, dtype=float).reshape(int(ng), 20, -1)
    sym = 0.5 * (P + P[::-1])
    anti = 0.5 * (P - P[::-1])
    e_s = np.sum(sym ** 2, axis=(0, 1))
    e_a = np.sum(anti ** 2, axis=(0, 1))
    ti = e_a / (e_s + e_a + 1e-300)
    prof = np.where(ti[None, :] > TI_TORSION, 0.5 * (P[0] - P[-1]), P.mean(axis=0))
    e = prof ** 2
    span = e[XF <= 0.5].sum(0) / (e.sum(0) + 1e-300)
    return ti, span


def cell_test(phi_sensor_4: np.ndarray, ng: int) -> dict:
    """Per slot B1/T1/B2/T2: is the labelled mode in its (torsion?, second order?) cell."""
    ti, span = mode_features(phi_sensor_4, ng)
    out = {}
    for j, m in enumerate(MODES):
        tor, sec = bool(ti[j] > TI_TORSION), bool(span[j] > SPAN_SECOND)
        out[m] = {"ti": float(ti[j]), "span": float(span[j]), "pass": (tor, sec) == EXPECTED_CELL[m]}
    return out


# ---------------------------------------------------------------- structure key
def params_key(params_json) -> str:
    """The structure key of data/labels_v2: SHA-256 of the stored params_json string (UTF-8).

    params_json is copied byte-identically into every record set of a structure (T11, T13, T17, T22 ... check
    it on read-back), and it identifies the structure across sets whose sample indices collide (T5 fresh_test
    indices 0..499 overlap the population's)."""
    s = str(np.asarray(params_json).reshape(()))
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def is_ng2_balcony(params: dict) -> bool:
    return int(params["Ng"]) == 2 and bool((params.get("balcony") or {}).get("enable", False))


# ---------------------------------------------------------------- io helpers
def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    keys: list[str] = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def read_csv(path: Path) -> list[dict]:
    return list(csv.DictReader(Path(path).open(encoding="utf-8"))) if Path(path).exists() else []


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=_json_default), encoding="utf-8")


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, Path):
        return o.as_posix()
    return str(o)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with Path(p).open("rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def write_hash_manifest(root: Path, out: Path, pattern: str = "**/*") -> dict:
    """SHA-256 of every file under root (relative posix path, bytes, sha256), tab-separated."""
    rows = []
    for p in sorted(Path(root).glob(pattern)):
        if p.is_file() and p.resolve() != Path(out).resolve():
            rows.append((p.relative_to(root).as_posix(), p.stat().st_size, sha256_file(p)))
    with Path(out).open("w", encoding="utf-8", newline="\n") as fh:
        fh.write("path\tbytes\tsha256\n")
        for r in rows:
            fh.write(f"{r[0]}\t{r[1]}\t{r[2]}\n")
    return {"n_files": len(rows), "bytes": int(sum(r[1] for r in rows)),
            "manifest_sha256": sha256_file(out)}
