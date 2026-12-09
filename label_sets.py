"""Label sets: which mode labels a stored sample is read with (T23, 2026-11-26).

    "orig"  the labels stored in the sample files (default; the loaders are bit-identical to before T23)
    "v2"    the Ng = 2 balcony B2/T2 relabel (T23, variant R1): for every Ng = 2 balcony deck matched against
            ref_modes_Ng2_Balcony.npz, the label fields are replaced by those in data/labels_v2/, computed by
            pipeline/z_relabel.py against ref_modes_Ng2_Balcony_v2.npz.  Every other structure, and every
            structure already matched against v2 (the T24 sets), is returned unchanged.

The override is keyed by structure, not by file or set: the key is the SHA-256 of the sample's params_json
string (`structure_key`), which every record set of a structure carries byte for byte (population, T11, T13,
T17, T22, T25 pools ...; T5 fresh_test / fresh_test_paperexc share their own 500).  So the same structure gets
the same labels in every record pool, as records.VariantSet requires.  The stored labels of a sample are checked
against those recorded at relabel time (matched_mode_indices), so a structure key cannot silently pick up the
labels of another structure.

Only label fields are replaced (LABEL_FIELDS: shapes, frequencies, matched indices, MACs, sensor shapes, sign
fields, matcher record, reference file).  Features are never touched.  Stale under v2, by design: the 8-d
edge_attr_cpsd / edge_attr_cpsd_resonance and their *_matched_freq_hz (sampled at the matched frequencies, read
only by the unused edge mode "cpsd_resonance").

One structure has no v2 labels: T5 fresh_test sample_0117 (no candidate reaches MAC 0.85 for T2 against v2; a
generator run with v2 would have rejected it).  Loading it under "v2" raises LabelUnavailable; filter with
`available()`.

Use:
    import label_sets as LS
    payload = LS.override_payload({k: d[k] for k in d.files}, "v2")      # any loader
    d = LS.load_sample(path, "v2")                                        # dict of every field
    ds = LS.load_eval_dataset(paths, edge_feature_mode="cpsd_full_orient", label_set="v2")
    EdgeGATConv_Modal_GNN.set_label_set("v2")    # every Phase2AEdgeDataset built afterwards (fr_train does this
                                                 # from Job.label_set)
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parent
LABELS_V2 = REPO / "data" / "labels_v2"
LABEL_SETS = ("orig", "v2")
TEMPLATE_ORIG_NAME = "ref_modes_Ng2_Balcony.npz"
TEMPLATE_V2_NAME = "ref_modes_Ng2_Balcony_v2.npz"

LABEL_FIELDS = (
    "y_mode_shape_abs", "y_mode_shape_signed", "phi_u3_sensor_4", "phi_u3_sensor_4_signed",
    "phi_u3_sensor_4_signed_norm",
    "y_mode_shape_scale", "y_mode_shape_signed_scale", "y_freq_hz", "matched_freq_hz", "matched_mode_indices",
    "selected_mode_indices_sensor_domain", "sign_flip_factors", "sign_reference_dot_before",
    "sign_reference_dot_after", "sign_reference_sensor_index", "sign_reference_sensor_node_id",
    "sign_fallback_used", "sign_ambiguous_flag", "sign_fallback_reason", "S4",
    "matched_mac", "matched_composite_score", "matched_ambiguity_flag", "matcher_result_json", "reference_file",
    "sign_alignment_ready", "sign_reference_template_sensor_4", "sign_rule_name", "sign_rule_description",
)


class LabelUnavailable(KeyError):
    """The structure has no labels in the requested label set."""


_INDEX: dict[str, dict] | None = None
_CACHE: dict[str, dict[str, np.ndarray]] = {}


def structure_key(params_json: Any) -> str:
    """SHA-256 of the params_json string (UTF-8): the structure key of data/labels_v2/index.csv."""
    s = str(np.asarray(params_json).reshape(()))
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def _index() -> dict[str, dict]:
    global _INDEX
    if _INDEX is None:
        f = LABELS_V2 / "index.csv"
        if not f.exists():
            raise FileNotFoundError(f"{f} missing: run pipeline/z_relabel.py --run")
        _INDEX = {r["params_sha256"]: r for r in csv.DictReader(f.open(encoding="utf-8"))}
    return _INDEX


def _v2_labels(key: str) -> dict[str, np.ndarray]:
    if key not in _CACHE:
        row = _index()[key]
        with np.load(LABELS_V2 / row["label_file"], allow_pickle=False) as d:
            if str(d["v2_status"]) != "ok":
                raise LabelUnavailable(f"{row['source']}/{row['sample']}: no v2 labels ({d['v2_status']})")
            _CACHE[key] = {k: d[k] for k in LABEL_FIELDS}
            _CACHE[key]["_stored_idx"] = np.asarray(d["stored_matched_mode_indices"])
    return _CACHE[key]


def needs_override(payload: dict) -> bool:
    """True for an Ng = 2 balcony deck whose stored labels come from the original (wrong) template."""
    if int(np.asarray(payload["Ng"]).reshape(())) != 2:
        return False
    params = json.loads(str(np.asarray(payload["params_json"]).reshape(())))
    if not bool((params.get("balcony") or {}).get("enable", False)):
        return False
    ref = Path(str(np.asarray(payload["reference_file"]).reshape(()))).name
    if ref == TEMPLATE_V2_NAME:
        return False                       # matched against v2 already (T24)
    if ref != TEMPLATE_ORIG_NAME:
        raise ValueError(f"Ng = 2 balcony sample with unexpected reference_file {ref!r}")
    return True


def override_payload(payload: dict, label_set: str = "orig") -> dict:
    """The sample's fields with the label fields of `label_set`.  "orig" returns `payload` itself (no copy,
    no change).  "v2" returns a new dict for an affected structure, `payload` itself otherwise."""
    if label_set == "orig":
        return payload
    if label_set != "v2":
        raise ValueError(f"unknown label_set {label_set!r}; expected one of {LABEL_SETS}")
    if not needs_override(payload):
        return payload
    key = structure_key(payload["params_json"])
    if key not in _index():
        raise LabelUnavailable(f"structure {key[:12]} (sample_index {int(np.asarray(payload['sample_index']))}) "
                               "is an Ng = 2 balcony deck with no entry in data/labels_v2")
    lab = _v2_labels(key)
    if not np.array_equal(np.asarray(payload["matched_mode_indices"]), lab["_stored_idx"]):
        raise RuntimeError(f"structure {key[:12]}: stored matched_mode_indices "
                           f"{np.asarray(payload['matched_mode_indices']).tolist()} differ from those relabelled "
                           f"({lab['_stored_idx'].tolist()})")
    out = dict(payload)
    for k in LABEL_FIELDS:
        out[k] = lab[k]
    return out


def available(payload_or_path, label_set: str = "orig") -> bool:
    """Can this sample be read under `label_set`?  (False only for the v2-infeasible structure(s).)"""
    if label_set == "orig":
        return True
    try:
        if isinstance(payload_or_path, (str, Path)):
            load_sample(payload_or_path, label_set)
        else:
            override_payload(payload_or_path, label_set)
        return True
    except LabelUnavailable:
        return False


def load_sample(path, label_set: str = "orig") -> dict:
    """Every field of a stored sample (np.load, allow_pickle=False), label fields from `label_set`."""
    with np.load(path, allow_pickle=False) as d:
        payload = {k: d[k] for k in d.files}
    return override_payload(payload, label_set)


def load_eval_dataset(paths, *, edge_feature_mode: str, label_set: str = "orig", shape_target_mode: str = "signed",
                      expected_n_modes: int = 4):
    """EdgeGAT evaluation samples with labels from `label_set`: an EdgeGATConv_Modal_GNN.Phase2AEdgeDataset over
    `paths` (in that order), built exactly as for training.  The node input is the module's current mode
    (EdgeGATConv_Modal_GNN.set_node_feature_mode).  Graph i is paths[i]; ds[i] -> (graph, y_freq_hz)."""
    import EdgeGATConv_Modal_GNN as eg
    return eg.Phase2AEdgeDataset([Path(p) for p in paths], edge_feature_mode=edge_feature_mode,
                                 shape_target_mode=shape_target_mode, expected_n_modes=expected_n_modes,
                                 label_set=label_set)


def summary() -> dict:
    """Counts of the v2 override table (for reports)."""
    rows = list(_index().values())
    return {"structures": len(rows),
            "by_source": {s: sum(r["source"] == s for r in rows) for s in sorted({r["source"] for r in rows})},
            "unavailable": [f"{r['source']}/{r['sample']}" for r in rows if r.get("v2_status") != "ok"]}
