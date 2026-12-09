"""Read-only comparison of stored unseen in-range scores by nominal deck symmetry (paper Section 3.3, check S1).

    python tools/run_stage.py pipeline/t27_symmetry_check.py

Run from the repository root with the pinned project Python. No model is loaded.
The only outputs are the neighboring CSV and Markdown files.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


OUT = Path("results/T27_downstream_orient/symmetry_check")
SAMPLES = Path("data/T24_unseen_in/samples")
SCORES = {
    "coh": Path("results/T26_ablation/score/T24_unseen_in_t26grid/per_sample.csv.gz"),
    "arch": Path("results/T25_downstream/score/T24_unseen_in_arch/per_sample.csv.gz"),
}
GROUPS = {
    "t26_grid_gat_coh_N2000": "coh",
    "t26_grid_sage_coh_N2000": "coh",
    "t25_arch_gat_none_N2000": "arch",
    "t25_arch_sage_none_N2000": "arch",
    "t25_arch_gat_orient_N2000": "arch",
    "t25_arch_sage_orient_N2000": "arch",
}
MODES = ("B1", "T1", "B2", "T2")
SEED = 20261204
N_BOOT = 2000


def sample_flags() -> pd.DataFrame:
    rows = []
    for path in sorted(SAMPLES.glob("*.npz")):
        with np.load(path, allow_pickle=False) as z:
            p = json.loads(str(z["params_json"]))
            ng = int(z["Ng"])
        b = p["balcony"]
        one_side = bool(b["enable"]) and b["side"] in ("left", "right")
        partial_diag = p["diag_pattern"] in ("single_partial_x", "single_partial_x_ng4")
        assert not partial_diag or ng == 4
        if one_side and partial_diag:
            kind = "balcony+partial_diagonal"
        elif one_side:
            kind = "one_sided_balcony"
        elif partial_diag:
            kind = "partial_diagonal"
        else:
            kind = "symmetric_nominal"
        rows.append({"sample": path.name, "Ng": ng, "asymmetry_type": kind,
                     "asymmetric": kind != "symmetric_nominal"})
    out = pd.DataFrame(rows)
    assert len(out) == 500 and out["sample"].is_unique
    return out


def scores() -> pd.DataFrame:
    frames = []
    cols = ["group", "seed", "ckpt", "sample", "Ng"] + [f"mac_{m}" for m in MODES]
    for source, path in SCORES.items():
        # Chunking avoids loading all checkpoints and cells into memory.
        for chunk in pd.read_csv(path, usecols=cols, chunksize=10000):
            chunk = chunk.loc[(chunk.ckpt == "best_model") & chunk.group.isin(GROUPS)]
            chunk = chunk.loc[chunk.group.map(GROUPS) == source]
            if not chunk.empty:
                frames.append(chunk.drop(columns="ckpt"))
    raw = pd.concat(frames, ignore_index=True)
    assert not raw.duplicated(["group", "seed", "sample"]).any()
    counts = raw.groupby(["group", "sample"]).seed.nunique()
    assert len(counts) == 6 * 500 and counts.eq(3).all()
    avg = raw.groupby(["group", "sample", "Ng"], as_index=False)[[f"mac_{m}" for m in MODES]].mean()
    flags = sample_flags()
    merged = avg.merge(flags, on=["sample", "Ng"], validate="many_to_one")
    assert len(merged) == 6 * 500
    return merged


def compare(group: pd.DataFrame, reference: pd.DataFrame, ngs: list[int], rng: np.random.Generator):
    """Equal-weight mean of within-Ng differences, resampled in each Ng/group stratum."""
    arrays = []
    for ng in ngs:
        a = group.loc[group.Ng == ng, [f"mac_{m}" for m in MODES]].to_numpy()
        s = reference.loc[reference.Ng == ng, [f"mac_{m}" for m in MODES]].to_numpy()
        if not len(a) or not len(s):
            raise ValueError(f"Missing comparison stratum Ng={ng}")
        arrays.append((a, s))
    point = np.mean([a.mean(axis=0) - s.mean(axis=0) for a, s in arrays], axis=0)
    if any(len(a) < 2 or len(s) < 2 for a, s in arrays):
        return point, np.full((2, len(MODES)), np.nan)
    boot = np.empty((N_BOOT, len(MODES)))
    for i in range(N_BOOT):
        boot[i] = np.mean([
            a[rng.integers(len(a), size=len(a))].mean(axis=0)
            - s[rng.integers(len(s), size=len(s))].mean(axis=0)
            for a, s in arrays
        ], axis=0)
    ci = np.quantile(boot, [0.025, 0.975], axis=0)
    return point, ci


def main() -> None:
    d = scores()
    rng = np.random.default_rng(SEED)
    rows = []
    for cell, cell_data in d.groupby("group", sort=True):
        ref = cell_data.loc[~cell_data.asymmetric]
        types = ["symmetric_nominal", "asymmetric", "one_sided_balcony",
                 "partial_diagonal", "balcony+partial_diagonal"]
        for kind in types:
            subset = (cell_data.loc[cell_data.asymmetric] if kind == "asymmetric"
                      else cell_data.loc[cell_data.asymmetry_type == kind])
            for ng in ["all", 2, 3, 4, 5]:
                g = subset if ng == "all" else subset.loc[subset.Ng == ng]
                if g.empty:
                    continue
                common_ng = sorted(set(g.Ng) & set(ref.Ng))
                r = ref.loc[ref.Ng.isin(common_ng)]
                row = {"cell": cell, "group": kind, "Ng": ng, "n": len(g),
                       "n_symmetric_reference": len(r), "comparison_Ng": ",".join(map(str, common_ng))}
                means = g[[f"mac_{m}" for m in MODES]].mean()
                for m in MODES:
                    row[f"mean_{m}"] = means[f"mac_{m}"]
                if kind != "symmetric_nominal":
                    point, ci = compare(g, r, common_ng, rng)
                    for j, m in enumerate(MODES):
                        row[f"diff_{m}"] = point[j]
                        row[f"lo95_{m}"] = ci[0, j]
                        row[f"hi95_{m}"] = ci[1, j]
                rows.append(row)
    out = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT / "symmetry_check.csv", index=False, float_format="%.6f")
    lines = ["# S1 symmetry check", "", "See the neighboring CSV for every cell, nominal symmetry group, asymmetry type, and Ng.", "",
             "## Method", "", "The in-range set has 500 structures. Read `params_json` from each sample NPZ and join by filename and Ng to stored `best_model` per-structure scores. Six cells each have three seeds; average MAC over seeds within each structure before grouping. The CSV gives sample counts and group means. Differences are asymmetric minus nominally symmetric, computed within Ng and averaged equally across the Ng strata available to that comparison. Thus the all-Ng difference is Ng-standardized, whereas each group mean is pooled by its observed structure counts. Each 95% percentile interval uses 2,000 bootstrap replicates, independently resampling structures within each Ng × group stratum (fixed RNG seed 20261204). For a specific Ng, the comparison has one stratum. A type absent at an Ng has no row. The single combined-type deck has a point estimate but no valid interval. No network or pipeline stage was run.", "",
             "## Flag and generator audit", "", "`symmetric_nominal` means no one-sided balcony and no `single_partial_x` diagonal. The other three types are `one_sided_balcony`, `partial_diagonal`, and their combination. This flag describes the main deck geometry, not exact symmetry of the assembled FE matrices.", "",
             "- `generate_population_dataset_modes4.py:153-199,220-246` samples balcony enable/side and diagonal pattern. `:280-313` copies those values to the solver; `:654-658` stores `params_json`. The unseen generator calls the in-range sampler (`pipeline/z_gen_unseen.py:245-259,293-318`) and writes samples (`:386-420`).",
             "- `grid_modal_Kinematic_MPC.py:234-269` shows that `global_x`, `staggered_x`, and no diagonals are mirror paired; `single_partial_x` (Ng=4 only) places one unpaired diagonal. `:435-468` shows that left/right balcony beams and their edge beams/braces are one-sided, whereas `both` repeats them on each side.",
             "- Girder spacing and count, longitudinal bottom beam with equal overhangs, front beam, and support spring magnitudes are mirrored across width (`grid_modal_Kinematic_MPC.py:372-381,416-433,476-482`); their sampled scalar values do not break left/right symmetry (`generate_population_dataset_modes4.py:205-246`). Added mass is uniform per selected element length on girders/crossbeams/balcony (`grid_modal_Kinematic_MPC.py:113-124,164-199`); it inherits balcony asymmetry but adds no independent type.",
             "- **Exact FE caveat:** the fixed stabilization spring acts on girder j=0 only (`grid_modal_Kinematic_MPC.py:102,483-485`), so even `symmetric_nominal` is not mathematically mirror-symmetric in the assembled model. It is common to every structure and is not a sampled asymmetry. The test cannot isolate its effect.", "",
             "## Results", "", "All-cell comparisons (mean MAC and standardized differences with 95% bootstrap intervals):", "",
             "| Cell | Group | n | Ng | B1 mean; Δ [95%] | T1 mean; Δ [95%] | B2 mean; Δ [95%] | T2 mean; Δ [95%] |", "|---|---|---:|---|---|---|---|---|"]
    for _, row in out.loc[(out.Ng == "all") & (out.group.isin(["symmetric_nominal", "asymmetric", "one_sided_balcony", "partial_diagonal", "balcony+partial_diagonal"]))].iterrows():
        vals = []
        for m in MODES:
            cell = f"{row[f'mean_{m}']:.3f}"
            if row.group != "symmetric_nominal":
                cell += f"; {row[f'diff_{m}']:+.3f}"
                if np.isfinite(row[f'lo95_{m}']):
                    cell += f" [{row[f'lo95_{m}']:+.3f}, {row[f'hi95_{m}']:+.3f}]"
                else:
                    cell += " [interval unavailable: n=1]"
            vals.append(cell)
        lines.append(f"| {row.cell} | {row.group} | {row.n} | {row.comparison_Ng} | " + " | ".join(vals) + " |")
    lines += ["", "## Verdict", "", "**Does not support** the proposed explanation for the coherency-only networks: the Ng-standardized asymmetric-minus-symmetric T1/T2 differences are negative or overlap zero in both architectures. The coherency-only networks retain intermediate torsion MAC on nominally symmetric decks, so the sampled one-sided features do not explain that intermediate accuracy. Zero-edge controls show a modest positive T1 shift but essentially no T2 gain; orientation controls retain high torsion MAC without a positive asymmetry effect. B1/B2 are usually slightly lower on asymmetric decks, consistent with a general distribution shift. The fixed one-sided stabilization spring prevents an exact symmetry test, and observational grouping cannot rule out other correlates of the sampled features. The combined-type subgroup has one structure and cannot support an interval-based conclusion.", ""]
    (OUT / "README.md").write_text("\n".join(lines), encoding="utf-8")
    print(out.loc[(out.Ng == "all") & (out.group == "asymmetric"),
                  ["cell", "n", "diff_T1", "lo95_T1", "hi95_T1", "diff_T2", "lo95_T2", "hi95_T2"]].to_string(index=False))
    print(d.groupby(["Ng", "asymmetry_type"]).size().div(6).astype(int).to_string())


if __name__ == "__main__":
    main()
