"""T25 / EC-18 analysis 2 - network error against the label's matching quality.

    python tools/run_stage.py pipeline/d_ec18_labelmac.py --sets paper_varexc
    python tools/run_stage.py pipeline/d_ec18_labelmac.py --sets T24_unseen_in          # sealed set: waits for the score file

The admission rule keeps a structure when every matched mode has MAC >= 0.85 against its template.  A structure with
a label MAC of 0.86 is a weaker label than one with 0.99.  Question (reviewer EC-18): does the network do worse on
the structures whose label matched the template less well?

Per test structure and mode: L = the label's matching MAC (`matched_mac` of the sample, read with the v2 label set:
label_sets.override_payload, so the 568-in-5500 Ng = 2 balcony decks carry their v2 MACs; T24 samples are matched
against v2 already) and N = the main network's MAC for that structure and mode (results/T25_downstream/score/<set>/
per_sample.csv.gz, group t25_main_N2000, checkpoint best_model, mean of the training seeds 123-125; seed-level
failure shares are reported too).  Outputs, in results/T25_downstream/ec18/:

  labelmac_<set>_per_structure.csv   sample, Ng, mode, label_mac, net_mac_mean, net_mac_s123.., n_seeds
  labelmac_<set>_spearman.csv        per mode (and pooled "all", and per Ng): n, Spearman rho, p, 95 % bootstrap CI
  labelmac_<set>_bins.csv            per mode (and "all") x label-MAC bin [0.85,0.90) [0.90,0.95) [0.95,0.99) [0.99,1]
                                     (and "<0.85" if any): n, network MAC mean / median / quartiles, failure share
                                     (network MAC < 0.8) on the seed-mean MAC and on every seed's MAC, Wilson 95 % CI,
                                     and the bin's share of all failures
  fig_ec18_labelmac_<set>.png/pdf

Sealed sets (T24_unseen_*): the score file is read only when it exists and is older than 5 minutes (the scoring chain
writes it); otherwise the stage exits with code 2 and writes nothing.

T27 (2026-12-02): `--results T27` reads results/T27_downstream_orient/score/<set>/per_sample.csv.gz, group t27_main_N2000 (default
under T27), and writes results/T27_downstream_orient/ec18/.  `--mock` (with --results T27): the _mock/ score tables, group
t27m_main_v2_N100.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
for _p in (str(REPO), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import d_common as D  # noqa: E402  (read only: the test-set registry and the score folder)

OUT = REPO / "results" / "T25_downstream" / "ec18"
SCORE = D.T25_RESULTS / "score"
FIG_GROUP = "t25_main_N2000"          # the network named in the figure title (T27: the --group used)
MODES = ("B1", "T1", "B2", "T2")          # the order of matched_mac in a sample
BINS = [("[0.85,0.90)", 0.85, 0.90), ("[0.90,0.95)", 0.90, 0.95), ("[0.95,0.99)", 0.95, 0.99), ("[0.99,1.00]", 0.99, 1.0 + 1e-9)]
FAIL = 0.8
MIN_AGE_S = 300


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (c - h, c + h)


def label_macs(set_name: str, samples: list[str]) -> pd.DataFrame:
    """Label MAC per structure and mode, v2 label set; sample_index and Ng from the file."""
    import label_sets as LS
    ts = D.test_sets()[set_name]
    rows = []
    for s in samples:
        keep = ("matched_mac", "Ng", "params_json", "reference_file", "sample_index", "matched_mode_indices")
        with np.load(ts.dir / s, allow_pickle=False) as d:
            payload = {k: d[k] for k in keep}
        if not LS.available(payload, "v2"):
            continue
        p = LS.override_payload(payload, "v2")
        mac = np.asarray(p["matched_mac"], float).reshape(-1)
        rows.append({"sample": s, "Ng": int(np.asarray(p["Ng"]).reshape(())),
                     "relabelled_v2": p is not payload, **{f"label_mac_{m}": float(mac[i]) for i, m in enumerate(MODES)}})
    return pd.DataFrame(rows)


def boot_rho(x: np.ndarray, y: np.ndarray, B: int = 1000, seed: int = 20261402) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = len(x)
    r = []
    for _ in range(B):
        i = rng.integers(0, n, n)
        r.append(stats.spearmanr(x[i], y[i]).statistic)
    return float(np.nanpercentile(r, 2.5)), float(np.nanpercentile(r, 97.5))


def run_set(set_name: str, group: str, ckpt: str) -> int:
    f = SCORE / set_name / "per_sample.csv.gz"
    if set_name.startswith("T24"):
        if not f.exists():
            print(f"[wait] {f} does not exist yet (the scoring chain has not written it)", flush=True)
            return 2
        age = time.time() - f.stat().st_mtime
        if age < MIN_AGE_S:
            print(f"[wait] {f} was modified {age:.0f} s ago (< {MIN_AGE_S} s): the chain may still be writing it", flush=True)
            return 2
    if not f.exists():
        print(f"[fail] {f} missing", flush=True)
        return 1
    usecols = ["group", "seed", "ckpt", "sample", "Ng"] + [f"mac_{m}" for m in MODES]
    sc = pd.read_csv(f, usecols=usecols)
    sc = sc[(sc["group"] == group) & (sc["ckpt"] == ckpt)]
    if sc.empty:
        print(f"[fail] no rows for group {group!r} ckpt {ckpt!r} in {f}", flush=True)
        return 1
    seeds = sorted(sc["seed"].unique())
    print(f"[{set_name}] {len(sc)} rows, seeds {seeds}, {sc['sample'].nunique()} structures", flush=True)
    lab = label_macs(set_name, sorted(sc["sample"].unique()))
    sc = sc[sc["sample"].isin(lab["sample"])]

    # long table: structure x mode
    recs = []
    wide = {m: sc.pivot(index="sample", columns="seed", values=f"mac_{m}") for m in MODES}
    lab = lab.set_index("sample")
    for m in MODES:
        w = wide[m]
        df = pd.DataFrame({"sample": w.index, "Ng": lab.loc[w.index, "Ng"].to_numpy(), "mode": m,
                           "relabelled_v2": lab.loc[w.index, "relabelled_v2"].to_numpy(),
                           "label_mac": lab.loc[w.index, f"label_mac_{m}"].to_numpy(),
                           "net_mac_mean": w.mean(axis=1).to_numpy(), "n_seeds": w.notna().sum(axis=1).to_numpy()})
        for s in w.columns:
            df[f"net_mac_s{s}"] = w[s].to_numpy()
        recs.append(df)
    L = pd.concat(recs, ignore_index=True)
    seedcols = [c for c in L.columns if c.startswith("net_mac_s")]
    L["label_bin"] = "<0.85"
    for name, lo, hi in BINS:
        L.loc[(L["label_mac"] >= lo) & (L["label_mac"] < hi), "label_bin"] = name
    OUT.mkdir(parents=True, exist_ok=True)
    L.to_csv(OUT / f"labelmac_{set_name}_per_structure.csv", index=False, float_format="%.10g")

    # Spearman
    srows = []

    def sp(d: pd.DataFrame, mode: str, scope: str) -> None:
        if len(d) < 10:
            return
        r = stats.spearmanr(d["label_mac"], d["net_mac_mean"])
        lo, hi = boot_rho(d["label_mac"].to_numpy(), d["net_mac_mean"].to_numpy())
        srows.append({"mode": mode, "scope": scope, "n": len(d), "spearman_rho": r.statistic, "p": r.pvalue,
                      "ci95_lo": lo, "ci95_hi": hi, "label_mac_min": d["label_mac"].min(),
                      "label_mac_median": d["label_mac"].median()})

    for m in MODES:
        d = L[L["mode"] == m]
        sp(d, m, "all Ng")
        for ng in sorted(d["Ng"].unique()):
            sp(d[d["Ng"] == ng], m, f"Ng={ng}")
    sp(L, "all", "all Ng (pooled over modes)")
    S = pd.DataFrame(srows)
    S.to_csv(OUT / f"labelmac_{set_name}_spearman.csv", index=False)

    # bins
    brows = []
    labels_bins = [b[0] for b in BINS] + ["<0.85"]
    for mode in list(MODES) + ["all"]:
        d0 = L if mode == "all" else L[L["mode"] == mode]
        tot_fail = int((d0["net_mac_mean"] < FAIL).sum())
        seed_fail_tot = int((d0[seedcols] < FAIL).sum().sum())
        for b in labels_bins:
            d = d0[d0["label_bin"] == b]
            if d.empty:
                continue
            k = int((d["net_mac_mean"] < FAIL).sum())
            sv = d[seedcols].to_numpy().ravel()
            sv = sv[~np.isnan(sv)]
            ks = int((sv < FAIL).sum())
            lo, hi = wilson(k, len(d))
            slo, shi = wilson(ks, len(sv))
            brows.append({"mode": mode, "label_mac_bin": b, "n": len(d), "share_of_structures": len(d) / len(d0),
                          "net_mac_mean": d["net_mac_mean"].mean(), "net_mac_median": d["net_mac_mean"].median(),
                          "net_mac_q25": d["net_mac_mean"].quantile(0.25), "net_mac_q75": d["net_mac_mean"].quantile(0.75),
                          "n_fail_seedmean": k, "fail_share_seedmean": k / len(d), "fail_ci95_lo": lo, "fail_ci95_hi": hi,
                          "n_seed_values": len(sv), "n_fail_seedlevel": ks, "fail_share_seedlevel": ks / len(sv),
                          "fail_seedlevel_ci95_lo": slo, "fail_seedlevel_ci95_hi": shi,
                          "bin_share_of_all_failures_seedmean": k / tot_fail if tot_fail else np.nan,
                          "bin_share_of_all_failures_seedlevel": ks / seed_fail_tot if seed_fail_tot else np.nan})
    B = pd.DataFrame(brows)
    B.to_csv(OUT / f"labelmac_{set_name}_bins.csv", index=False)
    figure(L, S, B, OUT / f"fig_ec18_labelmac_{set_name}", set_name)

    ps = S[S["scope"] == "all Ng"].set_index("mode")["spearman_rho"].round(3).to_dict()
    print(f"[{set_name}] Spearman (label MAC vs network MAC): {ps}; pooled "
          f"{S[S['mode'] == 'all']['spearman_rho'].round(3).tolist()}", flush=True)
    print(B[B["mode"] == "all"][["label_mac_bin", "n", "net_mac_mean", "net_mac_median", "fail_share_seedmean",
                                 "bin_share_of_all_failures_seedmean"]].round(3).to_string(index=False), flush=True)
    return 0


def figure(L: pd.DataFrame, S: pd.DataFrame, B: pd.DataFrame, path: Path, set_name: str) -> None:
    import matplotlib.pyplot as plt
    col = {"B1": "#2a78d6", "T1": "#eb6834", "B2": "#1baf7a", "T2": "#4a3aa7"}
    fig = plt.figure(figsize=(15, 7.2), constrained_layout=True)
    gs = fig.add_gridspec(2, 4)
    for k, m in enumerate(MODES):
        ax = fig.add_subplot(gs[0, k])
        d = L[L["mode"] == m]
        ax.scatter(d["label_mac"], d["net_mac_mean"], s=6, alpha=0.45, color=col[m])
        ax.axhline(FAIL, color="#e34948", lw=0.8, ls="--")
        r = S[(S["mode"] == m) & (S["scope"] == "all Ng")].iloc[0]
        ax.set_title(f"{m}: Spearman {r.spearman_rho:+.2f} [{r.ci95_lo:+.2f}, {r.ci95_hi:+.2f}], n={int(r.n)}", fontsize=9)
        ax.set_xlabel("label matching MAC")
        if k == 0:
            ax.set_ylabel("network MAC (seed mean)")
        ax.set_ylim(0, 1.02)
        ax.grid(color="#d4d4d0", lw=0.6)
    names = [b[0] for b in BINS]
    for j, (colname, ylabel, title) in enumerate((("net_mac_median", "network MAC, median (bar) and quartiles", "network MAC by label-MAC bin"),
                                                  ("fail_share_seedmean", f"share of structures with network MAC < {FAIL}",
                                                   "network failures by label-MAC bin"))):
        ax = fig.add_subplot(gs[1, 2 * j:2 * j + 2])
        w = 0.19
        for i, m in enumerate(MODES):
            x, y, lo, hi, n = [], [], [], [], []
            for bi, b in enumerate(names):
                r = B[(B["mode"] == m) & (B["label_mac_bin"] == b)]
                if r.empty:
                    continue
                r = r.iloc[0]
                x.append(bi + (i - 1.5) * w)
                y.append(r[colname])
                if j == 0:
                    lo.append(r["net_mac_median"] - r["net_mac_q25"]); hi.append(r["net_mac_q75"] - r["net_mac_median"])
                else:
                    lo.append(r["fail_share_seedmean"] - r["fail_ci95_lo"]); hi.append(r["fail_ci95_hi"] - r["fail_share_seedmean"])
                n.append(int(r["n"]))
            ax.bar(x, y, w * 0.92, color=col[m], label=m, alpha=0.85)
            yerr = np.clip(np.nan_to_num(np.asarray([lo, hi], dtype=float)), 0.0, None)   # float rounding at share 0
            ax.errorbar(x, y, yerr=yerr, fmt="none", ecolor="#0b0b0b", lw=0.8, capsize=1.5)
        ax.set_xticks(range(len(names)))
        n_all = [int(B[(B["mode"] == "all") & (B["label_mac_bin"] == b)]["n"].iloc[0]) if ((B["mode"] == "all") & (B["label_mac_bin"] == b)).any() else 0 for b in names]
        ax.set_xticklabels([f"{b}\n(n={nn} mode-structures)" for b, nn in zip(names, n_all)], fontsize=8)
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=9)
        ax.grid(axis="y", color="#d4d4d0", lw=0.6)
        if j == 0:
            ax.set_ylim(0.0, 1.02)
            ax.legend(ncol=4, fontsize=8, frameon=False, loc="lower right")
    fig.suptitle(f"EC-18: network error vs label matching quality - {set_name}, {FIG_GROUP}, best_model, mean of seeds 123-125",
                 fontsize=10)
    fig.savefig(path.with_suffix(".png"), dpi=200)
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--sets", nargs="+", default=["paper_varexc"])
    ap.add_argument("--group", default=None, help="default t25_main_N2000 (T27: t27_main_N2000; mock: t27m_main_v2_N100)")
    ap.add_argument("--ckpt", default="best_model")
    ap.add_argument("--results", choices=["T25", "T27"], default="T25",
                    help="T27: score tables and output under results/T27_downstream_orient")
    ap.add_argument("--mock", action="store_true", help="with --results T27: the _mock/ score tables and output")
    a = ap.parse_args()
    global OUT, SCORE, FIG_GROUP, MIN_AGE_S
    if a.results == "T27":                                   # T27 (2026-12-02)
        D.set_mock(a.mock)
        if a.mock:
            MIN_AGE_S = 0                                    # mock tables: no scoring chain to wait for
        OUT, SCORE = D.t27_results_root() / "ec18", D.t27_results_root() / "score"
        a.group = a.group or ("t27m_main_v2_N100" if a.mock else "t27_main_N2000")
        FIG_GROUP = a.group
    elif a.mock:
        raise SystemExit("--mock is for --results T27")
    a.group = a.group or "t25_main_N2000"
    rc = 0
    for s in a.sets:
        rc = max(rc, run_set(s, a.group, a.ckpt))
    return rc


if __name__ == "__main__":
    sys.exit(main())
