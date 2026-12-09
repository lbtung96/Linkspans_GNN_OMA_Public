"""Check the modal sign carried by stored development-set coherency.

Run from the repository root with tools/run_stage.py. No network is loaded.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import d_common as D  # noqa: E402
import label_sets as LS  # noqa: E402


def main() -> None:
    files = D.test_files("paper_varexc", label_set="v2")
    if len(files) != 500:
        raise ValueError(f"Expected 500 development structures; found {len(files)}")
    modes = ("B1", "T1", "B2", "T2")
    by_mode = {mode: {"all": [], "strong": [], "ok": 0, "n": 0,
                      "strong_ok": 0, "strong_n": 0} for mode in modes}
    for path in files:
        d = LS.load_sample(path, "v2")
        edges = np.asarray(d["edge_index"], dtype=np.int64)
        feat = np.asarray(d["edge_attr_cpsd_full"])
        bins = np.asarray(d["freq_bins_hz"])
        shapes = np.asarray(d["y_mode_shape_signed"])
        freqs = np.asarray(d["y_freq_hz"])
        if feat.shape != (edges.shape[1], 800) or bins.shape != (400,) or shapes.shape[1] != 4:
            raise ValueError(f"Unexpected feature/target layout: {path}")
        for k, mode in enumerate(modes):
            j = int(np.argmin(np.abs(bins - freqs[k])))
            real, imag = feat[:, 2*j], feat[:, 2*j+1]
            product = shapes[edges[0], k] * shapes[edges[1], k]
            valid = (real != 0) | (imag != 0)
            valid &= product != 0
            if not valid.any():
                raise ValueError(f"No valid edges: {path}, {mode}")
            agree = np.sign(real) == np.sign(product)
            strong = valid & (np.abs(product) > 0.1 * np.max(np.abs(product[valid])))
            if not strong.any():
                raise ValueError(f"No strong edges: {path}, {mode}")
            s = by_mode[mode]
            s["all"].append(float(np.mean(agree[valid])))
            s["strong"].append(float(np.mean(agree[strong])))
            s["ok"] += int(np.sum(agree[valid]))
            s["n"] += int(np.sum(valid))
            s["strong_ok"] += int(np.sum(agree[strong]))
            s["strong_n"] += int(np.sum(strong))
    out = D.t27_results_root() / "extra_coherency_sign"
    out.mkdir(parents=True, exist_ok=True)
    lines = ["# Coherency sign check (2026-12-04)", "",
             "Stored full-band coherency of 500 development-set structures, with v2 FE labels; no network inference.",
             "For each mode, use the retained frequency bin nearest its FE frequency. Directed edges with zero complex coherency or zero FE shape product are excluded. The strong subset has absolute FE shape product above 10% of its maximum among eligible edges of that structure and mode.",
             "", "| Mode | Median, all | 5th percentile, all | Pooled, all | Eligible edges | Median, strong | 5th percentile, strong | Pooled, strong | Strong edges |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for mode, s in by_mode.items():
        lines.append(f"| {mode} | {np.median(s['all']):.4f} | {np.percentile(s['all'], 5):.4f} | {s['ok']/s['n']:.4f} | {s['n']} | {np.median(s['strong']):.4f} | {np.percentile(s['strong'], 5):.4f} | {s['strong_ok']/s['strong_n']:.4f} | {s['strong_n']} |")
    lines += ["", "Reproduce: `python tools/run_stage.py pipeline/t27_coherency_sign.py`.", ""]
    (out / "README.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
