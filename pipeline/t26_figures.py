"""T26 figures: the model x edge-input overview (grid + summary) and the torsion-identification figures.

    python tools/run_stage.py pipeline/t26_figures.py [--sets val T24_unseen_in paper_varexc] [--torsion]
        [--run-roots runs/T25 runs/T26] [--score-roots results/T25_downstream/score results/T26_ablation/score]
        [--decomp-dirs results/T25_downstream/decomp results/T25_downstream/decomp_arch ...] [--seeds 123 124 125]

Writes results/T26_ablation/figures/ (PNG 300 dpi + PDF, d_figstyle's palette):

fig_grid_<set>          2 rows (EdgeGATConv, GraphSAGE) x 8 edge inputs (none, orientation, coherency 800-d, real 400-d,
                        magnitude 400-d, coherency + orientation, real + orientation, magnitude + orientation); N = 2000,
                        1000 epochs, the seeds --seeds.  A cell's runs are found by what each run folder says it is (model,
                        edge mode, N, epochs, v2 labels, sign-invariant loss, PSD node input, one record per structure,
                        data/T25_pool5000), not by name; if two runs claim one (model, input, seed), the T25 arch / sweep run
                        is kept (the EdgeGATConv coherency + orientation cell is t25_sweep_N2000_s123-125) and the choice is
                        printed.  Per cell and mode: one box per training seed of the per-structure MAC on the selected set
                        (no averaging of a structure over seeds), white diamond = that seed's mean; a dashed box = a seed
                        whose network does not identify torsion (validation rule of t26_torsion: validation T1 and T2 MAC >=
                        0.8).  Title: mean MAC over seeds +- SD over seeds (of each seed's mean over structures and modes)
                        and "torsion not identified in k/n seeds".  An untrained cell says "not run yet", a trained but
                        unscored one "not scored on <set>".  Per-structure rows come from d_score's folders
                        <score root>/<dir>/per_sample.csv.gz whose meta.json test_set is the selected set (e.g. score/val,
                        score/val_arch, score/T24_unseen_in_arch; the T26 runs' tagged folders the same way).
fig_grid_summary_<set>  heatmaps, rows model, columns edge input: synthetic mean MAC (selected set, mean over seeds), the real
                        bridges' (a) FE target / all FE nodes "ceiling", (b) the same frame "prop_hybrid", (c) SSI / sensor
                        nodes "zeroshot_hybrid" (d_decomp summary_groups.csv, arm = the cell's run group, mean over its
                        seeds), and torsion not identified k/n.  The numbers are also written to grid_summary_<set>.csv.
fig_torsion_share, fig_torsion_curves, fig_torsion_asymmetry   drawn by t26_torsion (or --torsion here, from its tables).
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
REPO = HERE.parent

import d_figstyle as F  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402

M = F.MODE_NAMES
FIG = REPO / "results" / "T26_ablation" / "figures"
MODELS = (("edgegat", "EdgeGATConv"), ("graphsage", "GraphSAGE"))
EDGE_COLS = (("zero", "none"), ("geom_orient", "orientation"), ("cpsd_full", "coherency (800-d)"),
             ("cpsd_real", "real (400-d)"), ("cpsd_mag", "magnitude (400-d)"),
             ("cpsd_full_orient", "coherency + orient."), ("cpsd_real_orient", "real + orient."),
             ("cpsd_mag_orient", "magnitude + orient."))
EDGE_LABEL = dict(EDGE_COLS)
EDGE_COLORS = {"zero": "#52514e", "geom_orient": "#2a78d6", "cpsd_full": "#c9a100", "cpsd_real": "#1baf7a",
               "cpsd_mag": "#e34948", "cpsd_full_orient": "#eb6834", "cpsd_real_orient": "#008300",
               "cpsd_mag_orient": "#4a3aa7"}
MODEL_MARKER = {"edgegat": "o", "graphsage": "s"}
MODEL_LABEL = dict(MODELS)
OK_COLOR, NOT_COLOR = F.S1, F.S2
SEED_PREF = ("arch", "sweep")          # on a duplicate (model, input, seed), keep the T25 arch / sweep run
GRID_KEY = {"N": 2000, "epochs": 1000, "shape_loss": "signinv", "node_mode": "psd", "records": "one", "pool": "T25_pool5000"}


# ============================================================================== shared helpers
def _f(x) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def _letter(k: int) -> str:
    return "(" + chr(97 + k) + ")"


def score_dirs(roots, test_set: str) -> list[Path]:
    """d_score output folders of one test set: meta.json test_set == test_set (score/val, score/val_arch, ...)."""
    out = []
    for root in roots:
        root = Path(root)
        if not root.is_dir():
            continue
        for d in sorted(root.iterdir()):
            mj = d / "meta.json"
            if mj.exists() and (d / "summary.csv").exists():
                try:
                    if json.loads(mj.read_text(encoding="utf-8")).get("test_set") == test_set:
                        out.append(d)
                except json.JSONDecodeError:
                    pass
    return out


def per_sample(dirs: list[Path], runs: set[str], ckpt: str = "best_model") -> dict[str, dict]:
    """run -> {'mac': (n, 4) array, 'samples': [...], 'source': dir} from per_sample.csv.gz (first folder holding the run)."""
    out: dict[str, dict] = {}
    for d in dirs:
        f = d / "per_sample.csv.gz"
        if not f.exists():
            continue
        acc: dict[str, list] = {}
        with gzip.open(f, "rt", newline="", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                if r["ckpt"] != ckpt or r["run"] not in runs or r["run"] in out:
                    continue
                acc.setdefault(r["run"], []).append((r["sample"], [float(r[f"mac_{m}"]) for m in M]))
        for run, v in acc.items():
            out[run] = {"samples": [s for s, _ in v], "mac": np.array([x for _, x in v]), "source": d}
    return out


def val_flags(roots) -> dict[str, dict]:
    """run -> validation T1 / T2 MAC (best_model) and the identification flag, from every score folder of set 'val'
    and from t26_torsion's val_computed.csv."""
    out = {}
    for d in score_dirs(roots, "val"):
        with open(d / "summary.csv", newline="", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                if r["ckpt"] == "best_model" and r["run"] not in out:
                    out[r["run"]] = {"T1": float(r["mac_T1"]), "T2": float(r["mac_T2"])}
    vc = REPO / "results" / "T26_ablation" / "torsion" / "val_computed.csv"
    if vc.exists():
        with open(vc, newline="", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                out.setdefault(r["run"], {"T1": float(r["mac_T1"]), "T2": float(r["mac_T2"])})
    for v in out.values():
        v["ok"] = v["T1"] >= 0.8 and v["T2"] >= 0.8
    return out


def grid_runs(run_roots, seeds) -> dict[tuple, list[dict]]:
    """(model, edge) -> run metas (one per seed) of the N = 2000 / 1000-epoch grid."""
    import t26_torsion as TT
    metas = TT.discover(run_roots, None)
    cells: dict[tuple, dict] = {}
    for m in metas:
        if m["model"] not in MODEL_LABEL or m["edge"] not in EDGE_LABEL or m["seed"] not in seeds:
            continue
        if any((m[k] if k != "pool" else m[k].split("/")[0]) != v for k, v in GRID_KEY.items()):
            continue
        key = (m["model"], m["edge"], m["seed"])
        if key in cells:
            keep = min((cells[key], m), key=lambda x: (x["family"] not in SEED_PREF,
                                                       SEED_PREF.index(x["family"]) if x["family"] in SEED_PREF else 9, x["run"]))
            print(f"  [grid] {key}: {cells[key]['run']} and {m['run']} - keeping {keep['run']}")
            cells[key] = keep
        else:
            cells[key] = m
    out: dict[tuple, list[dict]] = {}
    for (mo, ed, _s), m in sorted(cells.items(), key=lambda kv: kv[0]):
        out.setdefault((mo, ed), []).append(m)
    return out


def _group(run: str) -> str:
    import re
    return re.sub(r"_s\d+$", "", run)


def _box(ax, data, positions, color, width, dashed: list[bool]) -> None:
    bp = ax.boxplot(data, positions=positions, widths=width, showfliers=False, patch_artist=True, whis=(5, 95), manage_ticks=False)
    for patch, ds in zip(bp["boxes"], dashed):
        patch.set_facecolor(color); patch.set_alpha(0.22 if not ds else 0.06)
        patch.set_edgecolor(color); patch.set_linewidth(0.9); patch.set_linestyle("--" if ds else "-")
    for i, ds in enumerate(dashed):
        for key in ("whiskers", "caps"):
            for line in bp[key][2 * i:2 * i + 2]:
                line.set_color(color); line.set_linewidth(0.8); line.set_linestyle("--" if ds else "-")
        bp["medians"][i].set_color(F.MEDIAN_COLOR); bp["medians"][i].set_linewidth(1.0)
    # restore full opacity of the edges (patch alpha above applies to face and edge): redraw edge-only boxes
    for patch, ds in zip(bp["boxes"], dashed):
        p = patch.get_path().vertices
        ax.plot(p[:, 0], p[:, 1], color=color, lw=0.9, ls="--" if ds else "-", zorder=4)


# ============================================================================== grid
def fig_grid(test_set: str, score_roots, run_roots, seeds, out_dir: Path = FIG, ckpt: str = "best_model") -> list[dict]:
    cells = grid_runs(run_roots, seeds)
    dirs = score_dirs(score_roots, test_set)
    runs = {m["run"] for v in cells.values() for m in v}
    ps = per_sample(dirs, runs, ckpt)
    flags = val_flags(score_roots)
    summary = []
    with F.default_style(), plt.style.context("default"):
        fig, axes = plt.subplots(2, len(EDGE_COLS), figsize=(17.5, 6.6), sharey=True)
        k = 0
        for i, (mo, mlab) in enumerate(MODELS):
            for j, (ed, elab) in enumerate(EDGE_COLS):
                ax = axes[i, j]
                F.style_axes(ax)
                ax.tick_params(labelsize=7.5)
                head = f"{_letter(k)} {mlab}\n{elab}"
                k += 1
                metas = cells.get((mo, ed), [])
                rec = {"model": mo, "edge": ed, "test_set": test_set, "runs": ";".join(m["run"] for m in metas),
                       "n_seeds_trained": len(metas)}
                scored = [m for m in metas if m["run"] in ps]
                nflag = [m for m in metas if m["run"] in flags]
                k_not = sum(not flags[m["run"]]["ok"] for m in nflag)
                rec.update({"n_seeds_scored": len(scored), "torsion_not_identified": k_not, "n_flagged": len(nflag)})
                ax.set_ylim(0.0, 1.05); ax.set_xlim(0.4, 4.6)
                ax.set_xticks(np.arange(1, 5)); ax.set_xticklabels(list(M), fontsize=7.5)
                if not metas or not scored:
                    msg = "not run yet" if not metas else f"not scored on\n{test_set}"
                    ax.add_patch(Rectangle((0.4, 0.0), 4.2, 1.05, facecolor="#f2f2f0", edgecolor="none", zorder=0))
                    ax.text(2.5, 0.52, msg, ha="center", va="center", fontsize=8.5, color=F.AXIS_COLOR, style="italic")
                    ax.set_title(head + ("\n\n" if metas else "\n\n"), fontsize=8, color=F.INK_PRIMARY)
                    summary.append(rec)
                    continue
                scored = sorted(scored, key=lambda m: m["seed"])
                ns = len(scored)
                w = 0.78 / ns
                offs = (np.arange(ns) - (ns - 1) / 2.0) * w
                per_seed_mean = []
                for si, m in enumerate(scored):
                    mac = ps[m["run"]]["mac"]
                    per_seed_mean.append(float(mac.mean()))
                    bad = m["run"] in flags and not flags[m["run"]]["ok"]
                    for mi, mode in enumerate(M):
                        _box(ax, [mac[:, mi]], [mi + 1 + offs[si]], F.MODE_COLORS[mode], w * 0.85, [bad])
                        ax.scatter([mi + 1 + offs[si]], [mac[:, mi].mean()], marker="D", s=9, facecolor="white",
                                   edgecolor=F.MEDIAN_COLOR, linewidths=0.6, zorder=6)
                mu = float(np.mean(per_seed_mean))
                sd = float(np.std(per_seed_mean, ddof=1)) if ns > 1 else float("nan")
                n_struct = sorted({len(ps[m["run"]]["samples"]) for m in scored})
                rec.update({"mac_mean": mu, "mac_mean_sd_seeds": sd,
                            **{f"mac_{mode}": float(np.mean([ps[m['run']]['mac'][:, mi].mean() for m in scored]))
                               for mi, mode in enumerate(M)},
                            "per_seed_mac_mean": ";".join(f"{m['seed']}:{v:.4f}" for m, v in zip(scored, per_seed_mean)),
                            "n_structures": "/".join(map(str, n_struct)),
                            "sources": ";".join(sorted({str(ps[m['run']]['source'].relative_to(REPO)) for m in scored}))})
                pm = f"{mu:.3f} ± {sd:.3f}" if ns > 1 else f"{mu:.3f}"
                kn = f"torsion not identified {k_not}/{len(nflag)}" if nflag else "validation flag missing"
                ax.set_title(f"{head}\nMAC {pm} ({ns} seeds)\n{kn}", fontsize=8,
                             color=NOT_COLOR if k_not else F.INK_PRIMARY)
                print(f"  grid {test_set}: {mlab:<11} {elab:<22} seeds {','.join(str(m['seed']) for m in scored)}  MAC {pm}  "
                      f"not identified {k_not}/{len(nflag)}  n {rec['n_structures']}")
                summary.append(rec)
            axes[i, 0].set_ylabel(f"MAC vs FE target\n({test_set})", fontsize=8.5)
        handles = [Patch(facecolor=F.MODE_COLORS[m], alpha=0.35, edgecolor=F.MODE_COLORS[m], label=m) for m in M]
        handles += [Patch(facecolor="white", edgecolor=F.AXIS_COLOR, linestyle="--",
                          label="seed whose network does not identify torsion (validation T1 or T2 MAC < 0.8)"),
                    Line2D([], [], marker="D", ls="none", markerfacecolor="white", markeredgecolor=F.MEDIAN_COLOR,
                           markersize=4, label="seed mean")]
        fig.legend(handles=handles, loc="lower center", ncol=len(handles), fontsize=7.5, frameon=False,
                   bbox_to_anchor=(0.5, -0.035))
        fig.text(0.5, -0.065, f"N = 2000, 1000 epochs, best_model; per mode one box per training seed (left to right: "
                 f"{', '.join(str(s) for s in seeds)}), whiskers 5-95 %; structures are not averaged over seeds.",
                 ha="center", fontsize=7.5, color=F.AXIS_COLOR)
        fig.tight_layout(h_pad=1.2, w_pad=0.6)
        F.save(fig, out_dir, f"fig_grid_{test_set}")
    return summary


def decomp_rows(dirs) -> dict[tuple, dict]:
    out = {}
    for d in dirs:
        f = Path(d) / "summary_groups.csv"
        if not f.exists():
            continue
        meta = Path(d) / "meta.json"
        ck = json.loads(meta.read_text(encoding="utf-8")).get("ckpt", "best_model") if meta.exists() else "best_model"
        if ck != "best_model":
            continue
        with open(f, newline="", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                out.setdefault((r["arm"], r["frame"]), dict(r, source=str(Path(d).relative_to(REPO))))
    return out


REAL = (("real_a", "FE target, all FE nodes", "ceiling", "real (a): FE target, all FE nodes, ceiling"),
        ("real_b", "FE target, all FE nodes", "prop_hybrid", "real (b): FE target, all FE nodes, prop_hybrid"),
        ("real_c", "SSI, sensor nodes", "zeroshot_hybrid", "real (c): SSI, sensor nodes, zero-shot hybrid"))


def fig_grid_summary(test_set: str, summary: list[dict], decomp_dirs, out_dir: Path = FIG) -> None:
    dec = decomp_rows(decomp_dirs)
    cells = {(r["model"], r["edge"]): r for r in summary}
    for r in summary:
        groups = sorted({_group(x) for x in r["runs"].split(";") if x})
        for key, frame, col, _lab in REAL:
            hit = [dec[(g, frame)] for g in groups if (g, frame) in dec]
            r[key] = _f(hit[0][col]) if hit else float("nan")
            r[key + "_n_seeds"] = int(_f(hit[0]["n_seeds"])) if hit else 0
            r[key + "_source"] = hit[0]["source"] if hit else ""
    panels = [("mac_mean", f"synthetic mean MAC ({test_set})")] + [(k, lab) for k, _f_, _c, lab in REAL] + \
             [("not_share", "torsion not identified (k/n seeds, validation rule)")]
    with F.default_style(), plt.style.context("default"):
        fig, axes = plt.subplots(len(panels), 1, figsize=(10.5, 1.55 * len(panels) + 0.6))
        for p, (key, title) in enumerate(panels):
            ax = axes[p]
            Z = np.full((len(MODELS), len(EDGE_COLS)), np.nan)
            for i, (mo, _) in enumerate(MODELS):
                for j, (ed, _) in enumerate(EDGE_COLS):
                    r = cells.get((mo, ed))
                    if r is None:
                        continue
                    if key == "not_share":
                        Z[i, j] = r["torsion_not_identified"] / r["n_flagged"] if r.get("n_flagged") else np.nan
                    else:
                        Z[i, j] = _f(r.get(key))
            cmap = plt.get_cmap("Oranges" if key == "not_share" else "Blues").copy()
            cmap.set_bad("#f2f2f0")
            ax.imshow(np.ma.masked_invalid(Z), cmap=cmap, vmin=0.0, vmax=1.0, aspect="auto")
            for i, (mo, _) in enumerate(MODELS):
                for j, (ed, _) in enumerate(EDGE_COLS):
                    r = cells.get((mo, ed)) or {}
                    if key == "not_share":
                        txt = f"{r['torsion_not_identified']}/{r['n_flagged']}" if r.get("n_flagged") else \
                              ("not run yet" if not r.get("n_seeds_trained") else "no flag")
                    elif np.isfinite(Z[i, j]):
                        txt = f"{Z[i, j]:.3f}"
                        if key == "mac_mean" and np.isfinite(_f(r.get("mac_mean_sd_seeds"))):
                            txt += f"\n±{_f(r['mac_mean_sd_seeds']):.3f}"
                        if key.startswith("real") and r.get(key + "_n_seeds") not in (None, r.get("n_seeds_trained")):
                            txt += f"\n({r.get(key + '_n_seeds')} seeds)"
                    else:
                        txt = "not run yet" if not r.get("n_seeds_trained") else ("not scored" if key == "mac_mean" else "no decomp.")
                    val = Z[i, j]
                    ax.text(j, i, txt, ha="center", va="center", fontsize=7,
                            color="white" if np.isfinite(val) and val > 0.62 else F.INK_PRIMARY,
                            style="normal" if np.isfinite(val) else "italic")
            ax.set_yticks(range(len(MODELS))); ax.set_yticklabels([lab for _, lab in MODELS], fontsize=7.5)
            ax.set_xticks(range(len(EDGE_COLS)))
            ax.set_xticklabels([lab for _, lab in EDGE_COLS] if p == len(panels) - 1 else [], fontsize=7.5, rotation=0)
            ax.set_title(f"{_letter(p)} {title}", fontsize=8, loc="left", color=F.INK_PRIMARY)
            ax.set_xticks(np.arange(-0.5, len(EDGE_COLS)), minor=True); ax.set_yticks(np.arange(-0.5, len(MODELS)), minor=True)
            ax.grid(which="minor", color="white", linewidth=1.5); ax.tick_params(which="minor", length=0)
            for s in ax.spines.values():
                s.set_visible(False)
            ax.tick_params(which="major", length=0)
        fig.text(0.5, -0.01, "N = 2000, 1000 epochs, best_model; MAC and real-bridge values are means over the cell's seeds "
                 "(real bridges: d_decomp summary_groups.csv).", ha="center", fontsize=7.5, color=F.AXIS_COLOR)
        fig.tight_layout(h_pad=0.8)
        F.save(fig, out_dir, f"fig_grid_summary_{test_set}")
    cols = ["model", "edge", "test_set", "n_seeds_trained", "n_seeds_scored", "mac_mean", "mac_mean_sd_seeds"] + \
           [f"mac_{m}" for m in M] + ["per_seed_mac_mean", "torsion_not_identified", "n_flagged"] + \
           [x for k, *_ in REAL for x in (k, k + "_n_seeds", k + "_source")] + ["n_structures", "runs", "sources"]
    with open(out_dir / f"grid_summary_{test_set}.csv", "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        wr.writeheader()
        for r in summary:
            wr.writerow({c: ("%.6g" % r[c] if isinstance(r.get(c), float) else r.get(c, "")) for c in cols})
    print(f"  wrote grid_summary_{test_set}.csv")


# ============================================================================== torsion figures
def _std_runs(rows):
    """1000-epoch, sign-invariant, PSD-input, one-record, T25_pool5000 runs (the comparable design)."""
    return [r for r in rows if int(r["epochs"]) == 1000 and r["shape_loss"] == "signinv" and r["node_mode"] == "psd"
            and r["records"] == "one" and str(r["pool"]).startswith("T25_pool5000")]


def _b(x) -> bool:
    return x is True or str(x) == "True"


def fig_torsion_share(rows, out_dir: Path) -> None:
    rr = _std_runs(rows)
    series: dict[tuple, dict[int, list]] = {}
    for r in rr:
        series.setdefault((r["model"], r["edge"]), {}).setdefault(int(r["N"]), []).append(_b(r["torsion_identified"]))
    with F.default_style(), plt.style.context("default"):
        fig, axes = plt.subplots(1, 2, figsize=(11.0, 5.2), gridspec_kw={"width_ratios": [1.35, 1.0]})
        ax = axes[0]
        keys = sorted(series, key=lambda k: (k[0], [e for e, _ in EDGE_COLS].index(k[1]) if k[1] in EDGE_LABEL else 99))
        multi = [k for k in keys if len(series[k]) > 1]
        for si, key in enumerate(multi):
            Ns = sorted(series[key])
            sh = [np.mean(series[key][n]) for n in Ns]
            off = 1.0 + 0.035 * (si - (len(multi) - 1) / 2.0)
            x = np.array(Ns, float) * off
            ax.plot(x, sh, marker=MODEL_MARKER[key[0]], color=EDGE_COLORS.get(key[1], "#888"), lw=1.2, ms=5,
                    label=f"{MODEL_LABEL[key[0]]}, {EDGE_LABEL.get(key[1], key[1])}")
            for xi, n in zip(x, Ns):
                v = series[key][n]
                ax.annotate(f"{sum(v)}/{len(v)}", (xi, np.mean(v)), textcoords="offset points", xytext=(0, 5 + 7 * (si % 2)),
                            ha="center", fontsize=6.5, color=EDGE_COLORS.get(key[1], "#888"))
        ax.set_xscale("log")
        allN = sorted({n for k in multi for n in series[k]})
        ax.set_xticks(allN); ax.set_xticklabels([str(n) for n in allN], rotation=45, fontsize=7.5); ax.minorticks_off()
        ax.set_ylim(-0.05, 1.12)
        ax.set_xlabel("training population N", fontsize=9); ax.set_ylabel("share of runs with torsion identified", fontsize=9)
        ax.set_title("(a) torsion identified vs N (labels: identified k / n runs)", fontsize=9, loc="left")
        F.style_axes(ax); ax.tick_params(labelsize=8)
        ax.legend(fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.27), ncol=2)   # below: no data covered
        # (b) every model x input at N = 2000
        ax = axes[1]
        cells = [(mo, ed) for mo, _ in MODELS for ed, _ in EDGE_COLS]
        for ci, (mo, ed) in enumerate(cells):
            v = series.get((mo, ed), {}).get(2000)
            y = ci
            if not v:
                ax.text(0.02, y, "not run yet", va="center", fontsize=7, color=F.AXIS_COLOR, style="italic")
                continue
            ax.barh(y, np.mean(v), color=EDGE_COLORS.get(ed, "#888"), alpha=0.85, height=0.7)
            ax.text(min(np.mean(v), 0.86) + 0.02, y, f"{sum(v)}/{len(v)}", va="center", fontsize=7)
        ax.set_yticks(range(len(cells)))
        ax.set_yticklabels([f"{MODEL_LABEL[mo]}, {EDGE_LABEL[ed]}" for mo, ed in cells], fontsize=7)
        ax.invert_yaxis(); ax.set_xlim(0, 1.0)
        ax.set_xlabel("share of runs with torsion identified", fontsize=9)
        ax.set_title("(b) N = 2000, every model x edge input", fontsize=9, loc="left")
        F.style_axes(ax); ax.tick_params(labelsize=7.5)
        fig.text(0.5, 0.005, "Torsion identified = validation T1 and T2 MAC >= 0.8 (best_model).  1000 epochs, one excitation "
                 "record per structure, sign-invariant loss.", ha="center", fontsize=7.5, color=F.AXIS_COLOR)
        fig.tight_layout(rect=(0, 0.04, 1, 1))          # the legend under (a) is inside the layout; the note sits below it
        F.save(fig, out_dir, "fig_torsion_share")


def fig_torsion_curves(rows, hist, thr, out_dir: Path) -> None:
    rr = _std_runs(rows)

    def sel(model, edges, N):
        return [r for r in rr if r["model"] == model and r["edge"] in edges and int(r["N"]) == N]
    panels = [("EdgeGATConv, coherency + orient., N = 200", sel("edgegat", ("cpsd_full_orient",), 200)),
              ("EdgeGATConv, coherency + orient., N = 400", sel("edgegat", ("cpsd_full_orient",), 400)),
              ("EdgeGATConv, coherency + orient., N = 600", sel("edgegat", ("cpsd_full_orient",), 600)),
              ("EdgeGATConv, coherency + orient., N = 800", sel("edgegat", ("cpsd_full_orient",), 800)),
              ("GraphSAGE, coherency + orient., N = 2000", sel("graphsage", ("cpsd_full_orient",), 2000)),
              ("EdgeGATConv, N = 600: magnitude + orient. (solid),\nreal + orient. (dashed), orient. (dotted)",
               sel("edgegat", ("cpsd_mag_orient", "cpsd_real_orient", "geom_orient"), 600))]
    ls = {"cpsd_mag_orient": "-", "cpsd_real_orient": "--", "geom_orient": ":"}
    none_runs = [r for r in rr if r["edge"] == "zero"]
    P, T = thr["plateau_P_all_no_edge_runs"], thr["threshold_T"]
    with F.default_style(), plt.style.context("default"):
        fig, axes = plt.subplots(2, 3, figsize=(12.0, 6.8), sharey=True)
        for k, (title, sub) in enumerate(panels):
            ax = axes.flat[k]
            for r in none_runs:
                h = hist.get(r["run"])
                if h is not None:
                    ax.plot(h["epoch"], h["val_loss_shape"], color="#b9b8b3", lw=0.5, zorder=1)
            for r in sorted(sub, key=lambda r: _b(r["torsion_identified"])):
                h = hist.get(r["run"])
                if h is None:
                    continue
                ok = _b(r["torsion_identified"])
                ax.plot(h["epoch"], h["val_loss_shape"], color=OK_COLOR if ok else NOT_COLOR, lw=0.7,
                        ls=ls.get(r["edge"], "-") if k == 5 else "-", alpha=0.9, zorder=3 if not ok else 2)
            ax.axhline(P, color=F.AXIS_COLOR, lw=0.8, ls="--", zorder=4)
            ax.axhline(T, color=F.AXIS_COLOR, lw=0.8, ls=":", zorder=4)
            kn = sum(not _b(r["torsion_identified"]) for r in sub)
            ax.set_title(f"{_letter(k)} {title}\ntorsion not identified in {kn}/{len(sub)} runs", fontsize=8, loc="left")
            ax.set_yscale("log"); ax.set_ylim(0.004, 0.3); ax.set_xlim(0, 1000)
            F.style_axes(ax); ax.tick_params(labelsize=7.5)
            if k % 3 == 0:
                ax.set_ylabel("validation shape loss", fontsize=8.5)
            if k >= 3:
                ax.set_xlabel("epoch", fontsize=8.5)
        handles = [Line2D([], [], color=OK_COLOR, lw=1.2, label="torsion identified (validation T1, T2 MAC >= 0.8)"),
                   Line2D([], [], color=NOT_COLOR, lw=1.2, label="torsion not identified"),
                   Line2D([], [], color="#b9b8b3", lw=1.0, label="no edge input (both models, N = 2000)"),
                   Line2D([], [], color=F.AXIS_COLOR, lw=0.8, ls="--", label=f"no-torsion plateau P = {P:.3f}"),
                   Line2D([], [], color=F.AXIS_COLOR, lw=0.8, ls=":", label=f"escape threshold T = {T:.3f}")]
        fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=7.5, frameon=False, bbox_to_anchor=(0.5, -0.06))
        fig.tight_layout()
        F.save(fig, out_dir, "fig_torsion_curves")


def fig_torsion_asymmetry(rows, out_dir: Path) -> None:
    rr = [r for r in rows if np.isfinite(_f(r.get("lr_sep")))]
    panels = [("graphsage", "lr_sep", "GraphSAGE: |w(T+) - w(T-)| / SD(w)"),
              ("edgegat", "lr_sep", "EdgeGATConv: || h(T+) - h(T-) || / SD(h), edge embedding"),
              ("edgegat", "attn_lr_max", "EdgeGATConv: max over layers, heads |mean ln a(T+)/a(T-)|")]
    with F.default_style(), plt.style.context("default"):
        fig, axes = plt.subplots(1, 3, figsize=(12.0, 3.9), sharey=True)
        for k, (model, col, title) in enumerate(panels):
            ax = axes[k]
            sub = [r for r in rows if r["model"] == model and np.isfinite(_f(r.get(col)))]
            for r in sub:
                ok = _b(r["torsion_identified"])
                c = EDGE_COLORS.get(r["edge"], "#888")
                ax.scatter(_f(r[col]), _f(r["val_mac_torsion_min"]), s=22, marker=MODEL_MARKER[model],
                           facecolor=c if ok else "white", edgecolor=c, linewidths=1.0, alpha=0.9, zorder=3)
            ax.axhline(0.8, color=F.AXIS_COLOR, lw=0.8, ls=":")
            ax.set_title(f"{_letter(k)} {title}", fontsize=8, loc="left")
            ax.set_xlabel(col, fontsize=8.5)
            ax.set_ylim(-0.03, 1.03)
            F.style_axes(ax); ax.tick_params(labelsize=7.5)
        axes[0].set_ylabel("min(T1, T2) validation MAC", fontsize=8.5)
        edges = sorted({r["edge"] for r in rr}, key=lambda e: [x for x, _ in EDGE_COLS].index(e) if e in EDGE_LABEL else 99)
        handles = [Line2D([], [], marker="o", ls="none", markerfacecolor=EDGE_COLORS.get(e, "#888"),
                          markeredgecolor=EDGE_COLORS.get(e, "#888"), label=EDGE_LABEL.get(e, e)) for e in edges]
        handles += [Line2D([], [], marker="o", ls="none", markerfacecolor="white", markeredgecolor=F.AXIS_COLOR,
                           label="open: torsion not identified")]
        fig.legend(handles=handles, loc="lower center", ncol=len(handles), fontsize=7.5, frameon=False, bbox_to_anchor=(0.5, -0.07))
        fig.tight_layout()
        F.save(fig, out_dir, "fig_torsion_asymmetry")


def torsion_figures(tab_dir: Path, out_dir: Path, hist: dict, rows: list[dict], thr: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_torsion_share(rows, out_dir)
    fig_torsion_curves(rows, hist, thr, out_dir)
    if any(np.isfinite(_f(r.get("lr_sep"))) for r in rows):
        fig_torsion_asymmetry(rows, out_dir)


# ============================================================================== main
def main() -> int:
    import t26_torsion as TT
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sets", nargs="+", default=["val", "T24_unseen_in", "paper_varexc"])
    ap.add_argument("--run-roots", nargs="+", type=Path, default=list(TT.RUN_ROOTS))
    ap.add_argument("--score-roots", nargs="+", type=Path, default=list(TT.SCORE_ROOTS))
    ap.add_argument("--decomp-dirs", nargs="+", type=Path, default=None,
                    help="d_decomp output folders (default: results/T25_downstream/decomp* and results/T26_ablation/decomp*)")
    ap.add_argument("--seeds", nargs="+", type=int, default=[123, 124, 125])
    ap.add_argument("--out", type=Path, default=FIG)
    ap.add_argument("--torsion", action="store_true", help="also redraw the torsion figures from results/T26_ablation/torsion")
    a = ap.parse_args()
    dd = [p if p.is_absolute() else REPO / p for p in a.decomp_dirs] if a.decomp_dirs else \
        sorted(p for root in (REPO / "results" / "T25_downstream", REPO / "results" / "T26_ablation")
               if root.is_dir() for p in root.glob("decomp*") if p.is_dir())
    for s in a.sets:
        summ = fig_grid(s, a.score_roots, a.run_roots, set(a.seeds), a.out)
        fig_grid_summary(s, summ, dd, a.out)
    if a.torsion:
        tab = TT.OUT
        rows = TT.read_csv(tab / "runs.csv")
        thr = json.loads((tab / "thresholds.json").read_text(encoding="utf-8"))
        dirs = {m["run"]: m["run_dir"] for m in TT.discover(a.run_roots, None)}
        hist = {r["run"]: TT.history(Path(dirs[r["run"]])) for r in rows if r["run"] in dirs}
        torsion_figures(tab, a.out, hist, rows, thr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
