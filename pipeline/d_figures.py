"""T25 - the downstream figures, drawn from the result tables (and the stored per-node predictions) of the d_* stages.

    python tools/run_stage.py pipeline/d_figures.py [--which loss perf sweep ec04 sparse layouts decomp finetune robust]
    python tools/run_stage.py pipeline/d_figures.py --mock                 # on results/T25_downstream/_mock, into _mock/figures
    python tools/run_stage.py pipeline/d_figures.py --which sweep --fig-dir results/T25_downstream/_mock/figures_try   # real tables, other output folder
    python tools/run_stage.py pipeline/d_figures.py --which arch archshapes --test-set T24_unseen_in      # architecture x edge input (opt-in)
    python tools/run_stage.py pipeline/d_figures.py --test-set T24_unseen_in --score-tag _s123_127       # sweep drawn with seeds 123-127 only
        (tables from d_score --group sweep-nets s123-s127 --tag _s123_127, test set and --split val; fig_sweep_s123_127,
        fig_sweep_validation_s123_127, or fig_sweep / fig_sweep_validation with --plain-stems; star from score/<test set>; the untagged figures are not touched)

PNG (300 dpi; the loss curves 600) and PDF into results/T25_downstream/figures/.  Style, panels and palette are the previous paper's
(pipeline/d_figstyle.py, ported from experiments/E2_training_distribution/figures).  A figure whose tables are missing is skipped.

  loss      the main network's total loss, training loss by term, validation loss by term (the old fig1c, one row)
  perf      MAC per mode (box + every structure) and predicted vs true frequency with the +-10 % band, one network / checkpoint
  sweep     MAC per mode and frequency MAE (95 % structure bootstrap band; seed SD as error bars) against N, main network marked
  ec04      MAC per mode and frequency MAE for the four edge inputs of EC-04 at N = 600
  sparse    mean MAC and frequency error against the number of measured nodes, outer girders vs every girder, full / zeros references
  layouts   the measured nodes of each layout on one test deck (E14 stage-3 station rule)
  decomp    simulated -> measured: (a) ceiling vs FE, (b) sensors + propagation vs FE, (c) measured vs SSI; boxes and frequency scatters
  finetune  zero-shot vs fine-tuned MAC vs SSI and frequency; per-bridge paired changes per variant
  robust    change of MAC / frequency MAE against the white 60 s reference, per excitation condition
  sweepval  the sweep's validation learning curve: each network on its own validation set (d_score --split val) and its
            best validation losses against N (fig_sweep_validation; also the bottom row of fig_sweep)
  shapes    the archive's mode-shape grids (s10 fig8 / fig13 / fig15) from the stored per-node predictions:
            fig_modeshapes (one test deck: Ng 4 with balcony nearest the median mean MAC of the main group's seeds),
            fig_real_modeshapes (+ real_modeshapes_by_bridge/; the bridge nearest the median in every case and frame),
            fig_finetune_modeshapes (that bridge before / after fine-tuning, variant full, offset 1)

  arch      the paper's "GNN model x edge input" 2 x 3 MAC boxplots (fig_arch_inputs): rows GraphSAGE / EdgeGATConv, columns no edge
            features / orientation only / coherency + orientation; per-structure seed-mean MAC, per-mode means at the top, title mean
            MAC +- SD over seeds, n = test structures (opt-in: not in the default --which)
  archshapes  fig_arch_modeshapes: one test structure (the s10 median rule on the EdgeGATConv x coherency + orientation cell), FE
            target + the six networks' seed-123 predictions with MAC (opt-in); both read score/<test set>_arch (--arch-tag), then score/<test set>

Where the inputs are: results/T25_downstream/{score/<set>, sparse/<set>, decomp, finetune, robust}; networks' histories in runs/T25.

T27 (2026-12-02, the orientation redo): `--results T27` reads and writes results/T27_downstream_orient (figures/): main network
t27_main_N2000 (run t27_main_N2000_s123), sweep groups t27_sweep_N<N> (T27 names; reused runs included), and the mask arm's sparse
figure (fig_sparse_mask, group t27_mask_N2000).  Default --which there: loss perf sweep sweepval sparse layouts decomp finetune
robust shapes (no ec04 / arch).  --mock --results T27: the T27 mock groups in results/T27_downstream_orient/_mock.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import d_common as D  # noqa: E402
import d_figstyle as F  # noqa: E402

plt = F.plt
M = F.MODE_NAMES


_FIG_DIR: Path | None = None        # --fig-dir: write the figures here instead of <results>/figures (the tables are still read from <results>)


def _fig_dir() -> Path:
    if _FIG_DIR is not None:
        _FIG_DIR.mkdir(parents=True, exist_ok=True)
        return _FIG_DIR
    return D.out_dir("figures")


def _per_sample(score_dir: Path, run: str | None, ckpt: str, group: str | None = None) -> list[dict]:
    rows = D.read_csv(score_dir / "per_sample.csv.gz")
    return [r for r in rows if r["ckpt"] == ckpt and ((run and r["run"] == run) or (group and r["group"] == group))]


# ---------------------------------------------------------------------------------------------- loss
def fig_loss(run_dir: Path, stem: str = "fig_loss_curves") -> None:
    if not (run_dir / "training_history.csv").exists():
        return print(f"skip {stem}: no history in {run_dir}")
    h = F.load_history(run_dir)
    mark = {}
    sj = run_dir / "run_summary.json"
    if sj.exists():
        import json
        mark = {"best": json.loads(sj.read_text(encoding="utf-8"))["best_epoch"]}
    with F.default_style():
        F.loss_curves(h, _fig_dir(), stem, mark)


# ---------------------------------------------------------------------------------------------- perf
def fig_perf(score_dir: Path, run: str, ckpt: str = "best_model", stem: str = "fig_performance") -> None:
    rr = _per_sample(score_dir, run, ckpt)
    if not rr:
        return print(f"skip {stem}: no rows for {run} {ckpt} in {score_dir}")
    mac = {m: D.num(rr, f"mac_{m}") for m in M}
    freqs = {m: (D.num(rr, f"freq_true_{m}_hz"), D.num(rr, f"freq_pred_{m}_hz")) for m in M}
    limit = float(np.ceil(max(float(np.max(v)) for p in freqs.values() for v in p) * 1.08))
    mu = float(np.mean([mac[m].mean() for m in M]))
    with F.default_style(), plt.style.context("default"):
        fig, (a, b) = plt.subplots(1, 2, figsize=(11.0, 4.9))
        F.mac_panel(a, mac, f"mean MAC {mu:.3f}   n = {len(rr)}")
        F.freq_panel(b, freqs, limit, legend=True)
        fig.tight_layout()
        F.save(fig, _fig_dir(), stem)


# ---------------------------------------------------------------------------------------------- sweep / ec04
def _n_of(group: str) -> int:
    return int(re.search(r"_N(\d+)", group).group(1))


def fig_sweep(score_dir: Path, groups: list[str], main_group: str | None, ckpt: str = "best_model",
              stem: str = "fig_sweep", val_dir: Path | None = None, main_dir: Path | None = None) -> None:
    """(a) test MAC per mode, (b) test frequency MAE against N; with val_dir/val_curve.csv also the validation row
    (c, d: _val_panels).  main_dir: where the main network's star is read from (default score_dir; a tagged sweep-only
    score folder, --score-tag, has no main group, so the star then comes from the untagged folder)."""
    gs = {r["group"]: r for r in D.read_csv(score_dir / "group_summary.csv") if r["ckpt"] == ckpt}
    gm = gs if main_dir is None else {r["group"]: r for r in D.read_csv(Path(main_dir) / "group_summary.csv") if r["ckpt"] == ckpt}
    st = {r["group"]: r for r in D.read_csv(score_dir / "seed_table.csv") if r["ckpt"] == ckpt}
    groups = sorted([g for g in groups if g in gs], key=_n_of)
    if len(groups) < 1:
        return print(f"skip {stem}: no sweep groups in {score_dir}")
    n = np.array([_n_of(g) for g in groups])
    summ = [r for r in D.read_csv(score_dir / "summary.csv") if r["ckpt"] == ckpt]
    vrows = [r for r in D.read_csv(Path(val_dir) / "val_curve.csv") if r["ckpt"] == ckpt and r["group"] in groups] if val_dir else []
    with F.default_style(), plt.style.context("default"):
        if vrows:
            fig, ((a, b), (c, d)) = plt.subplots(2, 2, figsize=(9.0, 7.2), constrained_layout=True)
            _val_panels(c, d, vrows)
        else:
            fig, (a, b) = plt.subplots(1, 2, figsize=(9.0, 3.6), constrained_layout=True)
        for mi, m in enumerate(M):
            y = np.array([float(gs[g][f"mac_{m}"]) for g in groups])
            # the small-N results are bimodal (a mode is either learnt or collapsed), so mean +- SD hides them: every seed's own
            # MAC is a dot (the four modes side by side in each N's column), the line joins the seed means
            for g in groups:
                v = [float(r[f"mac_{m}"]) for r in summ if r["group"] == g]
                a.scatter([_n_of(g) * 1.045 ** (mi - (len(M) - 1) / 2)] * len(v), v, s=15, color=F.MODE_COLORS[m], marker=F.MODE_MARKERS[m],
                          alpha=0.6, linewidths=0, zorder=4)
            a.plot(n, y, color=F.MODE_COLORS[m], marker=F.MODE_MARKERS[m], ms=4, lw=1.0, alpha=0.75, label=m, zorder=3)
        a.axhline(0.9, color=F.AXIS_COLOR, lw=0.8)
        a.set_xscale("log"); a.set_xticks(n); a.set_xticklabels([str(v) for v in n], rotation=45)
        from matplotlib.ticker import NullFormatter
        for ax_ in (a, b):
            ax_.xaxis.set_minor_formatter(NullFormatter())
        a.set_xlabel("population size N (structures)"); a.set_ylabel("MAC vs FE target")
        a.set_title("(a) Test: mode shapes (dots: seeds; lines: seed means)", loc="left", fontsize=10); a.set_ylim(top=1.0)
        y = np.array([float(gs[g]["freq_mae_hz"]) for g in groups])
        lo = np.array([float(gs[g]["freq_mae_hz_lo"]) for g in groups]); hi = np.array([float(gs[g]["freq_mae_hz_hi"]) for g in groups])
        b.fill_between(n, lo, hi, color=F.S1, alpha=0.15, lw=0)
        b.plot(n, y, color=F.S1, marker="o", lw=1.4)
        for g in groups:                                                       # each seed's own value
            v = [float(r["freq_mae_hz"]) for r in summ if r["group"] == g]
            b.scatter([_n_of(g)] * len(v), v, s=8, color=F.AXIS_COLOR, alpha=0.6, zorder=4)
        b.set_xscale("log"); b.set_xticks(n); b.set_xticklabels([str(v) for v in n], rotation=45)
        b.xaxis.set_minor_formatter(NullFormatter())
        b.set_ylim(bottom=0); b.set_xlabel("population size N (structures)"); b.set_ylabel("frequency MAE (Hz)")
        b.set_title("(b) Test: frequencies (band: 95 % bootstrap; dots: seeds)", loc="left", fontsize=10)
        if main_group and main_group in gm:
            nm = _n_of(main_group)
            for m in M:
                a.scatter([nm], [float(gm[main_group][f"mac_{m}"])], marker="*", s=150, color=F.MODE_COLORS[m], edgecolor="black",
                          linewidths=0.8, zorder=6)
            b.scatter([nm], [float(gm[main_group]["freq_mae_hz"])], marker="*", s=150, color=F.S1, edgecolor="black", linewidths=0.8, zorder=6)
            ys = [float(gm[main_group][f"mac_{m}"]) for m in M]
            below = min(ys) > 0.25                                   # the label goes under the lowest star (above the highest if there is no room)
            a.annotate("main network", (nm, min(ys) if below else max(ys)), xytext=(0, -9 if below else 9), textcoords="offset points",
                       ha="center", va="top" if below else "bottom", fontsize=8)
        a.legend(loc="lower right", ncol=4, fontsize=8, frameon=True)
        F.save(fig, _fig_dir(), stem)


def fig_ec04(score_dir: Path, arms: dict[str, str], ckpt: str = "best_model", stem: str = "fig_ec04_edge_inputs") -> None:
    """arms: label -> group name (full / real / magnitude / orientation)."""
    gs = {r["group"]: r for r in D.read_csv(score_dir / "group_summary.csv") if r["ckpt"] == ckpt}
    st = {r["group"]: r for r in D.read_csv(score_dir / "seed_table.csv") if r["ckpt"] == ckpt}
    arms = {k: v for k, v in arms.items() if v in gs}
    if not arms:
        return print(f"skip {stem}: no groups")
    cols = ["#2a78d6", "#eb6834", "#1baf7a", "#4a3aa7"]
    with F.default_style(), plt.style.context("default"):
        fig, (a, b) = plt.subplots(1, 2, figsize=(9.0, 3.6), constrained_layout=True)
        w = 0.8 / len(arms)
        for i, (lab, g) in enumerate(arms.items()):
            x = np.arange(len(M)) + (i - (len(arms) - 1) / 2) * w
            y = [float(gs[g][f"mac_{m}"]) for m in M]
            lo = [float(gs[g][f"mac_{m}_lo"]) for m in M]; hi = [float(gs[g][f"mac_{m}_hi"]) for m in M]
            a.bar(x, y, w * 0.92, color=cols[i % 4], label=lab, yerr=[np.array(y) - lo, np.array(hi) - y], capsize=1.5, ecolor="black")
            b.bar([i], [float(gs[g]["freq_mae_hz"])], 0.7, color=cols[i % 4],
                  yerr=[[float(gs[g]["freq_mae_hz"]) - float(gs[g]["freq_mae_hz_lo"])], [float(gs[g]["freq_mae_hz_hi"]) - float(gs[g]["freq_mae_hz"])]],
                  capsize=2, ecolor="black")
        a.set_xticks(range(len(M))); a.set_xticklabels(M); a.set_ylim(0, 1.0); a.set_ylabel("MAC vs FE target")
        a.set_title("Mode shapes (bars: 95 % bootstrap)", loc="left", fontsize=10); a.legend(fontsize=7, loc="lower left")
        b.set_xticks(range(len(arms))); b.set_xticklabels(list(arms), rotation=20, fontsize=8); b.set_ylabel("frequency MAE (Hz)")
        b.set_title("Frequencies", loc="left", fontsize=10)
        F.save(fig, _fig_dir(), stem)


# ---------------------------------------------------------------------------------------------- sparse
def fig_sparse(sparse_dir: Path, group: str, stem: str = "fig_sparse") -> None:
    rows = [r for r in D.read_csv(sparse_dir / "group_summary.csv") if r["group"] == group]
    if not rows:
        return print(f"skip {stem}: group {group} not in {sparse_dir}")
    full = next(r for r in rows if r["variant"] == "full"); zero = next(r for r in rows if r["variant"] == "zeros")
    with F.default_style(), plt.style.context("default"):
        fig, (a, b) = plt.subplots(1, 2, figsize=(9.0, 3.6), constrained_layout=True)
        for fam, c, mk, lab in (("outer", F.S1, "o", "outer girders only"), ("all", F.S2, "s", "every girder")):
            rr = sorted([r for r in rows if r["family"] == fam], key=lambda r: int(r["level"][1:]))
            if not rr:
                continue
            x = [float(r["n_sensors_mean"]) for r in rr]
            for ax, col in ((a, "mac_mean"), (b, "freq_mae_hz")):
                y = np.array([float(r[col]) for r in rr])
                lo = np.array([float(r[f"{col}_lo"]) for r in rr]); hi = np.array([float(r[f"{col}_hi"]) for r in rr])
                ax.fill_between(x, lo, hi, color=c, alpha=0.12, lw=0)
                ax.plot(x, y, color=c, marker=mk, ms=5, lw=1.5, label=lab)
        for ax, col, txt in ((a, "mac_mean", "every node measured"), (a, "mac_mean", "nothing measured"), (b, "freq_mae_hz", "every node measured")):
            yv = float((full if txt.startswith("every") else zero)[col])
            ax.axhline(yv, color=F.AXIS_COLOR, lw=0.9)
            ax.annotate(txt, (ax.get_xlim()[1], yv), xytext=(-2, 3), textcoords="offset points", ha="right", fontsize=7.5, color=F.AXIS_COLOR)
        a.set_ylim(0, 1); a.set_xlabel("measured nodes (mean over test structures)"); a.set_ylabel("mean MAC")
        a.set_title("Mode shapes", loc="left", fontsize=10); a.legend(loc="lower right", fontsize=8)
        b.set_ylim(bottom=0); b.set_xlabel("measured nodes (mean over test structures)"); b.set_ylabel("mean |frequency error| (Hz)")
        b.set_title("Natural frequencies", loc="left", fontsize=10)
        F.save(fig, _fig_dir(), stem)


def fig_layouts(sparse_dir: Path, test_set: str, levels: list[int], stem: str = "fig_sparse_layouts", shown: int = 3) -> None:
    """The nodes each layout measures on one test deck: a four-girder deck without balcony, Nx 20, span nearest the median."""
    import json
    from matplotlib.collections import LineCollection
    import sensor_propagation as S3
    from generate_population_dataset_modes4 import _parse_params_json
    files = D.test_files(test_set)
    info = {}
    for f in files:
        with np.load(f, allow_pickle=True) as z:
            p = json.loads(str(z["params_json"]))
            info[f] = (int(z["Ng"]), int(z["Nx"]), bool(p["balcony"]["enable"]), float(p["L_mm"]))
    pick = [k for k, v in info.items() if v[0] == 4 and v[1] == 20 and not v[2]] or [k for k, v in info.items() if v[0] == 4]
    lmed = float(np.median([v[3] for v in info.values()]))
    f = min(pick, key=lambda k: (abs(info[k][3] - lmed), k.name))
    with np.load(f, allow_pickle=True) as z:
        sampled = _parse_params_json(z)
        xy = np.asarray(z["coords_xy_mm"], float) / 1000.0
        ei = np.asarray(z["edge_index"])
    coords = xy * 1000.0
    levels = sorted(levels)[:shown]
    segs = [[xy[a], xy[b]] for a, b in sorted({tuple(sorted(e)) for e in ei.T.tolist()})]
    pad = 0.5
    u0, u1, v0, v1 = xy[:, 0].min() - pad, xy[:, 0].max() + pad, xy[:, 1].min() - pad, xy[:, 1].max() + pad
    ph = 1.8 * (v1 - v0) / (u1 - u0)
    with F.default_style(), plt.style.context("default"):
        fig, axes = plt.subplots(len(levels), 2, figsize=(4.6, 0.35 + len(levels) * (ph + 0.15)), squeeze=False)
        for r, lv in enumerate(levels):
            for c, (fam, head, col, mk) in enumerate((("outer", "Outer girders only", F.S1, "o"), ("all", "Every girder", F.S2, "s"))):
                ax = axes[r, c]
                ax.add_collection(LineCollection(segs, colors="#e1e0d9", linewidths=0.5, zorder=1))
                ax.scatter(xy[:, 0], xy[:, 1], s=4, facecolors="white", edgecolors="#898781", linewidths=0.4, zorder=2)
                on = S3.station_nodes(coords, sampled, lv, fam)
                ax.scatter(xy[on, 0], xy[on, 1], s=20 if fam == "outer" else 17, marker=mk, color=col, edgecolors="white", linewidths=0.4, zorder=3)
                ax.set_xlim(u0, u1); ax.set_ylim(v0, v1); ax.set_aspect("equal"); ax.axis("off")
                ax.text(1.0, 0.5, f" {on.size} of\n {xy.shape[0]}", transform=ax.transAxes, fontsize=7, va="center")
                if r == 0:
                    ax.set_title(head, fontsize=9, loc="left")
                if c == 0:
                    ax.text(-0.02, 0.5, f"n = {lv}", transform=ax.transAxes, ha="right", va="center", fontsize=8.5)
        F.save(fig, _fig_dir(), stem)


# ---------------------------------------------------------------------------------------------- decomp
def fig_decomp(decomp_dir: Path, stem: str = "fig_decomposition", group: str = "t25_main_N2000") -> None:
    rows = D.read_csv(decomp_dir / "panels.csv")
    if not rows:
        return print(f"skip {stem}: no panels.csv in {decomp_dir}")
    titles = {"a": "(a) Simulated, every FE node\nvs FE target", "b": "(b) Simulated, sensors + propagation\nvs FE target",
              "c": "(c) Measured, sensors + propagation\nvs SSI"}
    data = {}
    for p in "abc":
        rr = [r for r in rows if r["panel"] == p and r["arm"] == group]   # one network group (its seeds), not every net
        key = {}
        for r in rr:                                          # mean over the networks (seeds) per bridge and mode
            key.setdefault((r["structure"], r["mode"]), []).append(r)
        data[p] = {k: (np.mean([float(x["mac"]) for x in v]), np.mean([float(x["pred_freq_hz"]) for x in v]), float(v[0]["ref_freq_hz"]))
                   for k, v in key.items()}
    limit = float(np.ceil(1.08 * max(max(v[1], v[2]) for d in data.values() for v in d.values())))
    with F.default_style(), plt.style.context("default"):
        fig, grid = plt.subplots(2, 3, figsize=(11.0, 7.6))
        for k, p in enumerate("abc"):
            mac = {m: np.array([v[0] for (s, mm), v in data[p].items() if mm == m]) for m in M}
            fr = {m: (np.array([v[2] for (s, mm), v in data[p].items() if mm == m]), np.array([v[1] for (s, mm), v in data[p].items() if mm == m])) for m in M}
            mu = float(np.mean([mac[m].mean() for m in M]))
            F.mac_panel(grid[0, k], mac, f"{titles[p]}\nmean MAC {mu:.3f}   n = {len(mac['B1'])}", ylabel="MAC" if k == 0 else "",
                        point_size=24, alpha=0.8)
            F.freq_panel(grid[1, k], fr, limit, legend=(k == 0), xlabel="Reference frequency (Hz)" + (" - FE target" if p != "c" else " - SSI"),
                         point_size=30, alpha=0.85)
            if k:
                grid[1, k].set_ylabel("")
        fig.tight_layout()
        F.save(fig, _fig_dir(), stem)


# ---------------------------------------------------------------------------------------------- finetune
def fig_finetune(ft_dir: Path, variant: str = "full", offset: int = 1, stem: str = "fig_finetune",
                 group: str = "t25_main_N2000") -> None:
    rows = [r for r in D.read_csv(ft_dir / "finetune.csv")
            if r["variant"] == variant and int(r["val_offset"]) == offset and r["group"] == group]
    if not rows:
        return print(f"skip {stem}: no rows for {variant} offset {offset}")
    key = {}
    for r in rows:
        key.setdefault((r["held_out"], r["mode"]), []).append(r)
    agg = {k: {c: float(np.mean([float(x[c]) for x in v])) for c in ("mac_vs_ssi", "mac_vs_ssi_zeroshot", "pred_freq_hz", "pred_freq_zeroshot_hz", "ssi_freq_hz")}
           for k, v in key.items()}
    limit = float(np.ceil(1.08 * max(max(v["ssi_freq_hz"], v["pred_freq_hz"], v["pred_freq_zeroshot_hz"]) for v in agg.values())))
    with F.default_style(), plt.style.context("default"):
        fig, grid = plt.subplots(2, 2, figsize=(7.6, 7.2))
        for k, (tag, mcol, fcol, title) in enumerate((("zs", "mac_vs_ssi_zeroshot", "pred_freq_zeroshot_hz", "(a) Zero-shot"),
                                                       ("ft", "mac_vs_ssi", "pred_freq_hz", f"(b) Fine-tuned ({variant})"))):
            mac = {m: np.array([v[mcol] for (s, mm), v in agg.items() if mm == m]) for m in M}
            fr = {m: (np.array([v["ssi_freq_hz"] for (s, mm), v in agg.items() if mm == m]), np.array([v[fcol] for (s, mm), v in agg.items() if mm == m])) for m in M}
            mu = float(np.mean([mac[m].mean() for m in M]))
            F.mac_panel(grid[0, k], mac, f"{title}\nmean MAC {mu:.3f}   n = {len(mac['B1'])}", ylabel="MAC vs SSI" if k == 0 else "",
                        point_size=24, alpha=0.8)
            F.freq_panel(grid[1, k], fr, limit, legend=(k == 0), xlabel="SSI frequency (Hz)", point_size=30, alpha=0.85)
            if k:
                grid[1, k].set_ylabel("")
        fig.tight_layout()
        F.save(fig, _fig_dir(), stem)


def fig_finetune_paired(ft_dir: Path, offset: int = 1, stem: str = "fig_finetune_paired",
                        group: str = "t25_main_N2000") -> None:
    rows = [r for r in D.read_csv(ft_dir / "paired_changes.csv") if int(r["val_offset"]) == offset and r["group"] == group]
    if not rows:
        return print(f"skip {stem}: no paired_changes.csv rows")
    variants = sorted({r["variant"] for r in rows})
    cols = [F.S1, F.S2, "#1baf7a", "#4a3aa7"]
    with F.default_style(), plt.style.context("default"):
        fig, ax = plt.subplots(figsize=(7.6, 3.6), constrained_layout=True)
        br = list(D.C.LOOCV)
        for i, v in enumerate(variants):
            for j, b in enumerate(br):
                r = [x for x in rows if x["variant"] == v and x["held_out"] == b]
                if r:
                    ax.scatter(j + (i - (len(variants) - 1) / 2) * 0.18, float(r[0]["d_mac_ssi"]), color=cols[i % 4], s=26, zorder=3,
                               label=v if j == 0 else None)
        ax.axhline(0, color=F.AXIS_COLOR, lw=0.9)
        ax.set_xticks(range(len(br))); ax.set_xticklabels(br, rotation=30, ha="right", fontsize=8)
        ax.set_ylabel("MAC vs SSI: fine-tuned - zero-shot"); ax.set_title("Per-bridge paired change (mean over modes and seeds)", loc="left", fontsize=10)
        ax.grid(True, color=F.GRID_COLOR, lw=0.6); ax.legend(fontsize=8)
        F.save(fig, _fig_dir(), stem)


# ---------------------------------------------------------------------------------------------- robust
def fig_robust(robust_dir: Path, group: str, ckpt: str = "best_model", stem: str = "fig_robustness") -> None:
    rows = [r for r in D.read_csv(robust_dir / "robust_summary.csv") if r["group"] == group and r["ckpt"] == ckpt and r["factor"] != "reference"]
    if not rows:
        return print(f"skip {stem}: no robust rows for {group}")
    with F.default_style(), plt.style.context("default"):
        fig, (a, b) = plt.subplots(1, 2, figsize=(9.0, 0.9 + 0.32 * len(rows)), constrained_layout=True, sharey=True)
        y = np.arange(len(rows))[::-1]
        for ax, col, lab in ((a, "d_mac_mean", "change of mean MAC vs white 60 s"), (b, "d_freq_mae_hz", "change of frequency MAE (Hz)")):
            v = np.array([float(r[col]) for r in rows]); lo = np.array([float(r[f"{col}_lo"]) for r in rows]); hi = np.array([float(r[f"{col}_hi"]) for r in rows])
            ax.errorbar(v, y, xerr=[v - lo, hi - v], fmt="o", color=F.S1, ecolor=F.AXIS_COLOR, capsize=2, ms=5)
            ax.axvline(0, color=F.AXIS_COLOR, lw=0.9); ax.set_xlabel(lab); ax.grid(True, color=F.GRID_COLOR, lw=0.6)
        a.set_yticks(y); a.set_yticklabels([f"{r['test_set']} ({r['factor']})" for r in rows], fontsize=8)
        F.save(fig, _fig_dir(), stem)



# ---------------------------------------------------------------------------------------------- sweep: validation curve
def fig_sweep_val(val_dir: Path, groups: list[str], ckpt: str = "best_model", stem: str = "fig_sweep_validation") -> None:
    """The sweep's validation learning curve: (c) mean MAC of each network on ITS OWN validation structures (d_score
    --split val; dots: the seeds, line: their mean) and (d) the run's best validation total and shape loss
    (run_summary.json; dots: seeds), against N.  Drawn as the bottom row of fig_sweep when the test panels exist too."""
    rows = [r for r in D.read_csv(val_dir / "val_curve.csv") if r["ckpt"] == ckpt and r["group"] in groups]
    if not rows:
        return print(f"skip {stem}: no val_curve.csv rows in {val_dir}")
    with F.default_style(), plt.style.context("default"):
        fig, (c, d) = plt.subplots(1, 2, figsize=(9.0, 3.6), constrained_layout=True)
        _val_panels(c, d, rows)
        F.save(fig, _fig_dir(), stem)


def _val_panels(c, d, rows: list[dict]) -> None:
    ns = sorted({_n_of(r["group"]) for r in rows})
    for ax, cols, ylab in ((c, (("mac_mean", "mean MAC", F.S1, "o"),), "MAC vs FE target (own validation set)"),
                           (d, (("best_val_loss", "total", F.S1, "o"), ("best_val_loss_shape", "shape", F.S2, "s")),
                            "best validation loss")):
        for col, lab, colr, mk in cols:
            vals = {n: [float(r[col]) for r in rows if _n_of(r["group"]) == n and r.get(col) not in (None, "")] for n in ns}
            for n in ns:
                ax.scatter([n] * len(vals[n]), vals[n], s=12, color=colr, alpha=0.55, marker=mk, zorder=4, linewidths=0)
            xs = [n for n in ns if vals[n]]
            ax.plot(xs, [float(np.mean(vals[n])) for n in xs], color=colr, marker=mk, ms=5, lw=1.4, label=lab, zorder=5)
        ax.set_xscale("log"); ax.set_xticks(ns); ax.set_xticklabels([str(v) for v in ns], rotation=45)
        ax.set_xlabel("population size N (structures)"); ax.set_ylabel(ylab)
    from matplotlib.ticker import NullFormatter
    for ax in (c, d):
        ax.xaxis.set_minor_formatter(NullFormatter())
    c.set_title("(c) Validation MAC (dots: seeds = split draws)", loc="left", fontsize=10); c.set_ylim(0.0, 1.0)
    d.set_yscale("log"); d.set_title("(d) Best validation loss (dots: seeds)", loc="left", fontsize=10)
    d.legend(fontsize=8, loc="upper right")


# ---------------------------------------------------------------------------------------------- mode-shape grids
# The archive's s10 fig8 / fig13 / fig15, drawn from the per-node predictions the d_* stages store (nothing re-inferred;
# every MAC is recomputed from the stored prediction and checked against the stage's table).  Predictions are NOT
# sign-aligned (a flipped mode is a genuine error; noted on stdout); SSI shapes are sign-aligned to the FE target at their
# nearest FE nodes (an identified mode's global sign is arbitrary), as in the archive.
def _median_pick(per: dict[str, dict[str, float]], eligible: list[str]) -> str:
    """s10's representative(): over the runs in `per` (run -> item -> mean MAC), percentiles ranked over ALL items; the
    eligible item with the smallest largest distance from the 50th percentile, then the smallest summed distance, then
    the name."""
    pct = {}
    for run, d in per.items():
        order = sorted(d, key=lambda x: (d[x], x))
        pct[run] = {x: i / max(1, len(order) - 1) for i, x in enumerate(order)}
    return min(eligible, key=lambda x: (max(abs(pct[r][x] - 0.5) for r in per), sum(abs(pct[r][x] - 0.5) for r in per), x))


def _unit(a: np.ndarray) -> np.ndarray:
    return a / np.maximum(np.max(np.abs(a), axis=0, keepdims=True), 1e-300)


def fig_modeshapes(score_dir: Path, test_set: str, run: str, group: str, ckpt: str = "best_model",
                   stem: str = "fig_modeshapes") -> None:
    """s10 fig8: signed mode shapes, FE target vs prediction, on one test structure.  Selection (s10's rule, deterministic):
    the four-girder test decks with a balcony; among them the one nearest the median mean MAC of every seed of `group`
    at once (percentiles over the whole test set).  Shapes: the prediction `run` stored (score/<set>/preds/<run>__<ckpt>.npz)."""
    import json
    pf = score_dir / "preds" / f"{run}__{ckpt}.npz"
    rows = [r for r in D.read_csv(score_dir / "per_sample.csv.gz") if r["ckpt"] == ckpt and r["group"] == group]
    if not rows or not pf.exists():
        return print(f"skip {stem}: no rows for {group} / no {pf.name}")
    per = {}
    for r in rows:
        per.setdefault(r["run"], {})[r["sample"]] = float(r["mac_mean"])
    ts = D.test_sets().get(test_set)
    sdir = ts.dir if ts else Path(test_set)
    names = sorted(per[run])

    def balcony(nm: str) -> bool:
        with np.load(sdir / nm, allow_pickle=True) as z:
            return bool(json.loads(str(z["params_json"]))["balcony"]["enable"])
    elig = [nm for nm in names if "_Ng4_" in nm and balcony(nm)] or [nm for nm in names if "_Ng4_" in nm] or names
    pick = _median_pick({k: v for k, v in per.items() if sorted(v) == names}, elig)
    with np.load(pf, allow_pickle=False) as z:
        nm_list = [str(x) for x in z["names"]]
        off = np.concatenate([[0], np.cumsum(z["node_counts"])])
        i = nm_list.index(pick)
        pred = z["pred"][off[i]:off[i + 1]].astype(float)
        target = z["target"][off[i]:off[i + 1]].astype(float)
    with np.load(sdir / pick, allow_pickle=True) as z:
        xy = np.asarray(z["coords_xy_mm"], float) / 1000.0
    row = next(r for r in rows if r["run"] == run and r["sample"] == pick)
    macs = {}
    for c, m in enumerate(M):
        macs[m] = D.mac(pred[:, c], target[:, c])
        if abs(macs[m] - float(row[f"mac_{m}"])) > 1e-5:
            raise RuntimeError(f"{run} {pick} {m}: MAC {macs[m]:.6f} does not reproduce per_sample.csv ({row[f'mac_{m}']})")
        if float(np.dot(pred[:, c], target[:, c])) < 0:
            print(f"  [note] {run} {pick} {m}: prediction is sign-flipped against the target")
    print(f"  {stem}: {pick} ({len(elig)} eligible) " + "  ".join(f"{m} {macs[m]:.3f}" for m in M))
    F.modeshapes_2x2(xy, _unit(target), _unit(pred), macs, _fig_dir(), stem,
                     note=f"{run}, {ckpt}; {test_set} structure {pick} (Ng 4 with balcony, nearest the median mean MAC "
                          f"of {group}'s seeds)")


REAL_CASES = (("ceiling", "(a) Simulated,\nall FE nodes"), ("prop_hybrid", "(b) Simulated,\nsensors + FP"),
              ("zeroshot_hybrid", "(c) Measured,\nsensors + FP"))
REAL_REC = "r0"           # the simulated cases' record shown (the decomposition's means are over r0-r2)


def _bridge_geometry(s: str) -> dict:
    """FE coordinates and target (T19 sims), sensor nodes, nearest FE nodes (graph package), SSI shapes (field inputs v2)."""
    z = np.load(D.DATA / "T19" / "sims" / f"{s}__{REAL_REC}.npz")
    pkg = np.load(D.REPO / "phase3_real_graphs" / s / "graph_package.npz", allow_pickle=False)
    d = np.load(D.C.REAL_FEATURES / s / "phase3_dataset_corrected.npz", allow_pickle=False)
    tgt = z["fe_target"].astype(float)
    si, nf = pkg["sensor_node_indices"].astype(int), pkg["nearest_fe_node_idx"].astype(int)
    ssi_raw = d["y_mode_shape_ssi"].astype(float)
    sign = np.sign(np.sum(ssi_raw * tgt[nf], axis=0))
    return {"xy": z["fe_coords"] / 1000.0, "xy_sens": pkg["node_coords_xy_mm"][si] / 1000.0, "target_raw": tgt,
            "target": _unit(tgt), "ssi_raw": ssi_raw, "ssi": _unit(ssi_raw * np.where(sign == 0, 1.0, sign)),
            "sensor_idx": si, "nearest_fe": nf, "n_fe": tgt.shape[0], "pred": {}, "mac": {}}


def _add_case(r: dict, key: str, p: np.ndarray, topo: str, ref: dict | None, tol: float, label: str) -> None:
    n_fe = r["n_fe"]
    p_sens = p[r["sensor_idx"]] if topo == "hybrid" else p[r["nearest_fe"]]
    r["mac"][key] = {}
    for c, m in enumerate(M):
        fe, sv = D.mac(p[:n_fe, c], r["target_raw"][:, c]), D.mac(p_sens[:, c], r["ssi_raw"][:, c])
        if ref is not None and m in ref:
            ref_fe, ref_sv = ref[m]
            if (ref_fe is not None and abs(fe - ref_fe) > tol) or abs(sv - ref_sv) > tol:
                raise RuntimeError(f"{label} {m}: stored prediction does not reproduce the stage's table "
                                   f"({fe:.6f}/{sv:.6f} vs {ref_fe}/{ref_sv})")
        r["mac"][key][m] = (fe, sv)
        if float(np.dot(p[:n_fe, c], r["target_raw"][:, c])) < 0:
            print(f"  [note] {label} {m}: prediction is sign-flipped against the FE target")
    r["pred"][key] = _unit(p[:n_fe])


def _real_rep(decomp_rows: list[dict], net: str) -> str | None:
    """s10's real_representative over the bridges present: per case (ceiling, prop_hybrid, zeroshot_hybrid) and frame
    (FE, SSI), the bridge's mean MAC (over modes and records) ranked; the bridge with the smallest largest distance from
    the 50th percentile, then the smallest summed distance, then the name."""
    rr = [r for r in decomp_rows if r["net"] == net]
    br = sorted({r["structure"] for r in rr}, key=list(D.C.LOOCV).index)
    if not br:
        return None
    dev = {s: [] for s in br}
    for v, _ in REAL_CASES:
        for col in ("mac_vs_fe_all_fe_nodes", "mac_vs_ssi_sensor_nodes"):
            mean = {s: float(np.mean([float(r[col]) for r in rr if r["structure"] == s and r["variant"] == v])) for s in br}
            for i, s in enumerate(sorted(br, key=lambda s: (mean[s], s))):
                dev[s].append(abs(i / max(1, len(br) - 1) - 0.5))
    return min(br, key=lambda s: (max(dev[s]), sum(dev[s]), s))


def fig_real_modeshapes(decomp_dir: Path, net: str, stem: str = "fig_real_modeshapes") -> str | None:
    """s10 fig13: on the representative bridge (_real_rep), FE target, SSI (sensor nodes), and the predictions of the three
    decomposition cases (record r0 for the two simulated ones), each with MAC vs FE target and vs SSI; every bridge also in
    figures/real_modeshapes_by_bridge/.  From decomp/preds/<net>.npz; MACs checked against decomposition.csv.gz (1e-6)."""
    rows = D.read_csv(decomp_dir / "decomposition.csv.gz")
    pf = decomp_dir / "preds" / f"{net}.npz"
    rep = _real_rep(rows, net)
    if rep is None or not pf.exists():
        return print(f"skip {stem}: no decomposition rows / predictions for {net}")
    z = np.load(pf)
    for s in sorted({r["structure"] for r in rows if r["net"] == net}, key=list(D.C.LOOCV).index):
        r = _bridge_geometry(s)
        for v, _ in REAL_CASES:
            rec = "field" if v.startswith("zeroshot") else REAL_REC
            ref = {x["mode"]: (float(x["mac_vs_fe_all_fe_nodes"]), float(x["mac_vs_ssi_sensor_nodes"])) for x in rows
                   if x["net"] == net and x["structure"] == s and x["variant"] == v and x["record"] == rec}
            _add_case(r, v, z[f"{s}|{rec}|{v}"].astype(float), "fe" if v == "ceiling" else "hybrid", ref, 1e-6, f"{net} {s} {v}")
        note = f"{net}; {s}; simulated cases: record {REAL_REC}; FP = field propagation"
        if s == rep:
            print(f"  {stem}: representative bridge {s}  " + "  ".join(
                f"{v} FE {np.mean([r['mac'][v][m][0] for m in M]):.3f} SSI {np.mean([r['mac'][v][m][1] for m in M]):.3f}"
                for v, _ in REAL_CASES))
            F.real_modeshapes(r, list(REAL_CASES), _fig_dir(), stem, note=note + " (representative bridge)")
        F.real_modeshapes(r, list(REAL_CASES), _fig_dir() / "real_modeshapes_by_bridge", f"{stem}_{s}", note=note)
    return rep


def fig_finetune_modeshapes(ft_dir: Path, net: str, bridge: str | None, variant: str = "full", ckpt: str = "best_model",
                            offset: int = 1, stem: str = "fig_finetune_modeshapes") -> None:
    """s10 fig15: the fig_real_modeshapes bridge (else the median rule over the fine-tuning rows) before and after
    fine-tuning: FE target, SSI, the zero-shot prediction and the prediction of the fold that held the bridge out
    (finetune/preds/<net>__<variant>__<ckpt>__v<offset>.npz).  MAC vs SSI checked against finetune.csv (1e-5)."""
    pf = ft_dir / "preds" / f"{net}__{variant}__{ckpt}__v{offset}.npz"
    rows = [r for r in D.read_csv(ft_dir / "finetune.csv") if r["net"] == net and r["variant"] == variant
            and r["start_ckpt"] == ckpt and int(r["val_offset"]) == offset]
    if not rows or not pf.exists():
        return print(f"skip {stem}: no fine-tuning rows / {pf.name}")
    held = sorted({r["held_out"] for r in rows}, key=list(D.C.LOOCV).index)
    if bridge not in held:
        per = {"ft": {b: float(np.mean([float(r["mac_vs_ssi"]) for r in rows if r["held_out"] == b])) for b in held},
               "zs": {b: float(np.mean([float(r["mac_vs_ssi_zeroshot"]) for r in rows if r["held_out"] == b])) for b in held}}
        bridge = _median_pick(per, held)
    z = np.load(pf)
    r = _bridge_geometry(bridge)
    for key, col, lab in (("zs", "mac_vs_ssi_zeroshot", "zero-shot"), ("ft", "mac_vs_ssi", "fine-tuned")):
        ref = {x["mode"]: (None, float(x[col])) for x in rows if x["held_out"] == bridge}
        _add_case(r, key, z[f"{bridge}|{key}"].astype(float), "hybrid", ref, 1e-5, f"{net} {bridge} {lab}")
    print(f"  {stem}: {bridge}  " + "  ".join(f"{k} FE {np.mean([r['mac'][k][m][0] for m in M]):.3f} "
                                              f"SSI {np.mean([r['mac'][k][m][1] for m in M]):.3f}" for k in ("zs", "ft")))
    F.real_modeshapes(r, [("zs", "(a) Zero-shot"), ("ft", f"(b) Fine-tuned\n({variant})")], _fig_dir(), stem,
                      note=f"{net}; {bridge}; fine-tuning {variant}, start {ckpt}, validation offset {offset}")

# ---------------------------------------------------------------------------------------------- architecture x edge input
# The previous paper's "GNN model x edge input" comparison (Section 3.2): 2 x 3 MAC boxplots, rows GraphSAGE / EdgeGATConv, columns
# no edge features / edge orientation only / complex coherency + orientation (the main design), and one test structure's mode shapes
# for the six networks.  Networks: the t25_arch_* jobs and the sweep's N = 2000 networks (EdgeGATConv x coherency + orientation, the
# sixth cell); d_score writes the tables (`--group arch` + the three sweep networks, --tag _arch; or the sweep networks from the
# test set's own score folder: _arch_rows reads each group from <set><arch tag> first, then from <set>).
ARCH_HEADS = {"none": "no edge\nfeatures", "orient": "orientation\nonly", "cohorient": "coherency +\norientation"}
ARCH_BLOCKS = [(D.ARCH_MODELS["sage"], 3), (D.ARCH_MODELS["gat"], 3)]


def arch_groups(mock: bool = False) -> dict[tuple[str, str], str]:
    """(model key, input key) -> the seed-free run name of each cell of the grid (D.ARCH_GROUP; the mock networks in a mock run)."""
    if not mock:
        return dict(D.ARCH_GROUP)
    g = {(mk, ik): f"t25m_arch_{arm}_v2_N100" for arm, (mk, _a, _e, ik) in D.ARCH_ARMS.items()}
    g[("gat", "cohorient")] = "t25m_sweep_v2_N100"
    return g


def _arch_rows(score_dir: Path, fallback_dir: Path | None, groups, ckpt: str) -> tuple[dict, dict]:
    """per_sample rows of each group (checkpoint `ckpt`): from score_dir, a group not there from fallback_dir.
    -> ({group: rows}, {group: the score folder they came from, which also holds its preds/})."""
    out: dict[str, list] = {}
    where: dict[str, Path] = {}
    for d in (score_dir, fallback_dir):
        need = {g for g in groups if g not in out}
        if not need or d is None or not (Path(d) / "per_sample.csv.gz").exists():
            continue
        for r in D.read_csv(Path(d) / "per_sample.csv.gz"):
            if r["ckpt"] == ckpt and r["group"] in need:
                out.setdefault(r["group"], []).append(r)
                where[r["group"]] = Path(d)
    return out, where


def _arch_mac_panel(ax, mac: dict, title: str, ylabel: str) -> None:
    """d_figstyle.mac_panel's box + jittered points + diamond mean, with the per-mode means printed at the TOP."""
    pos = np.arange(1, len(M) + 1)
    F.box_overlay(ax, [mac[m] for m in M], pos, [F.MODE_COLORS[m] for m in M], point_size=8, alpha=0.45)
    ax.scatter(pos, [float(np.mean(mac[m])) for m in M], marker="D", s=30, facecolor="white", edgecolor=F.MEDIAN_COLOR,
               linewidths=1.0, zorder=6)
    for p, m in zip(pos, M):
        ax.text(p, 1.03, "%.3f" % np.mean(mac[m]), ha="center", va="bottom", fontsize=8.5, color=F.INK_PRIMARY)
    ax.set_xticks(pos); ax.set_xticklabels(list(M))
    ax.set_ylabel(ylabel, fontsize=11, color=F.INK_PRIMARY)
    ax.set_ylim(0.0, 1.13); ax.set_yticks(np.arange(0.0, 1.01, 0.2))
    ax.set_title(title, fontsize=10.5, color=F.INK_PRIMARY)
    F.style_axes(ax)


def fig_arch_inputs(score_dir: Path, fallback_dir: Path | None, groups: dict, ckpt: str = "best_model",
                    stem: str = "fig_arch_inputs") -> None:
    """2 x 3 grid (rows GraphSAGE / EdgeGATConv; columns no edge features / orientation only / coherency + orientation).  Per cell:
    MAC per mode of every test structure, each structure's MAC averaged over the cell's training seeds (one point per structure;
    box, jitter, diamond = mean, the four per-mode means printed at the top); title: mean MAC over the modes and structures,
    +- SD over the seeds of each seed's own mean (ddof 1), n = test structures."""
    rows, where = _arch_rows(score_dir, fallback_dir, groups.values(), ckpt)
    miss = [g for g in groups.values() if g not in rows]
    if miss:
        return print(f"skip {stem}: no per-structure rows of {miss} in {score_dir}" + (f" or {fallback_dir}" if fallback_dir else ""))
    with F.default_style(), plt.style.context("default"):
        fig, axes = plt.subplots(2, 3, figsize=(10.8, 7.7), sharey=True)
        for k, (mk, ik) in enumerate(D.ARCH_GRID):
            g = groups[(mk, ik)]
            rr = rows[g]
            seeds = sorted({r["seed"] for r in rr})
            samples = sorted({r["sample"] for r in rr})
            tab = {(r["sample"], r["seed"]): r for r in rr}
            mac = {m: np.array([np.mean([float(tab[(x, sd)][f"mac_{m}"]) for sd in seeds if (x, sd) in tab]) for x in samples])
                   for m in M}
            per_seed = np.array([np.mean([float(r["mac_mean"]) for r in rr if r["seed"] == sd]) for sd in seeds])
            mu, spread = float(per_seed.mean()), D.sd(per_seed)
            pm = f"{mu:.3f} \u00b1 {spread:.3f}" if len(seeds) > 1 else f"{mu:.3f}"
            print(f"  {stem}: ({chr(97 + k)}) {g:<34} seeds {','.join(seeds)}  n {len(samples)}  mean MAC {pm}  "
                  + "  ".join(f"{m} {mac[m].mean():.3f}" for m in M) + f"   [{where[g].name}]")
            _arch_mac_panel(axes[k // 3, k % 3], mac,
                            f"({chr(97 + k)}) {D.ARCH_MODELS[mk]}\n{D.ARCH_INPUTS[ik]}\nmean MAC {pm}   n = {len(samples)}",
                            "MAC vs FE target" if k % 3 == 0 else "")
        fig.tight_layout()
        F.save(fig, _fig_dir(), stem)


def fig_arch_modeshapes(score_dir: Path, fallback_dir: Path | None, test_set: str, groups: dict, seed: int = 123,
                        ckpt: str = "best_model", stem: str = "fig_arch_modeshapes") -> None:
    """One test structure, the six networks of the grid (their seed-`seed` runs, stored predictions: score/<set>/preds/
    <run>__<ckpt>.npz; nothing re-inferred).  Rows B1 T1 B2 T2; columns FE target, GraphSAGE x (none, orientation, coherency +
    orientation), EdgeGATConv x (same); the MAC above every prediction, recomputed and checked against per_sample.csv.gz (1e-5).
    Structure rule (deterministic, fig_modeshapes' s10 rule applied to the grid's sixth cell, the EdgeGATConv x coherency +
    orientation network): among the test set's four-girder decks with a balcony (else any four-girder deck, else any), the one
    whose mean MAC under that cell's seeds is nearest the median of the whole test set (_median_pick: percentile ranks per seed,
    smallest largest distance from the 50th percentile, then smallest summed distance, then the name).  Predictions are not
    sign-aligned (a mode shape's sign is arbitrary under the sign-invariant loss; MAC is sign-blind)."""
    import json
    rows, where = _arch_rows(score_dir, fallback_dir, groups.values(), ckpt)
    miss = [g for g in groups.values() if g not in rows]
    if miss:
        return print(f"skip {stem}: no per-structure rows of {miss}")
    ref = groups[("gat", "cohorient")]
    per: dict[str, dict[str, float]] = {}
    for r in rows[ref]:
        per.setdefault(r["run"], {})[r["sample"]] = float(r["mac_mean"])
    names = sorted(next(iter(per.values())))
    ts = D.test_sets().get(test_set)
    sdir = ts.dir if ts else Path(test_set)

    def balcony(nm: str) -> bool:
        with np.load(sdir / nm, allow_pickle=True) as z:
            return bool(json.loads(str(z["params_json"]))["balcony"]["enable"])
    elig = [nm for nm in names if "_Ng4_" in nm and balcony(nm)] or [nm for nm in names if "_Ng4_" in nm] or names
    pick = _median_pick({k: v for k, v in per.items() if sorted(v) == names}, elig)
    cells, target, xy_macs = [], None, {}
    for mk, ik in D.ARCH_GRID:
        g = groups[(mk, ik)]
        run = f"{g}_s{seed}"
        pf = where[g] / "preds" / f"{run}__{ckpt}.npz"
        if not pf.exists():
            return print(f"skip {stem}: no {pf}")
        with np.load(pf, allow_pickle=False) as z:
            nm_list = [str(x) for x in z["names"]]
            off = np.concatenate([[0], np.cumsum(z["node_counts"])])
            i = nm_list.index(pick)
            pred = z["pred"][off[i]:off[i + 1]].astype(float)
            tgt = z["target"][off[i]:off[i + 1]].astype(float)
        if target is None:
            target = tgt
        elif not np.allclose(target, tgt, atol=1e-6):
            raise RuntimeError(f"{run}: the stored FE target of {pick} differs from the other networks'")
        row = next(r for r in rows[g] if r["run"] == run and r["sample"] == pick)
        macs = {}
        for c, m in enumerate(M):
            macs[m] = D.mac(pred[:, c], target[:, c])
            if abs(macs[m] - float(row[f"mac_{m}"])) > 1e-5:
                raise RuntimeError(f"{run} {pick} {m}: MAC {macs[m]:.6f} does not reproduce per_sample.csv ({row[f'mac_{m}']})")
            if float(np.dot(pred[:, c], target[:, c])) < 0:
                print(f"  [note] {run} {pick} {m}: prediction is sign-flipped against the target")
        print(f"  {stem}: {run:<36} " + "  ".join(f"{m} {macs[m]:.3f}" for m in M))
        cells.append((ARCH_HEADS[ik], _unit(pred), macs))
    with np.load(sdir / pick, allow_pickle=True) as z:
        xy = np.asarray(z["coords_xy_mm"], float) / 1000.0
    print(f"  {stem}: {pick} ({len(elig)} eligible; seed {seed}; {ckpt})")
    F.arch_modeshapes(xy, _unit(target), cells, ARCH_BLOCKS, _fig_dir(), stem,
                      note=f"seed-{seed} networks, {ckpt}; {test_set} structure {pick} (Ng 4"
                           f"{' with balcony' if balcony(pick) else ''}, nearest the median mean MAC of {ref}'s seeds); "
                           f"predictions not sign-aligned")


# ---------------------------------------------------------------------------------------------- driver
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--which", nargs="+", default=None,
                    help="default: loss perf sweep sweepval ec04 sparse layouts decomp finetune robust shapes "
                         "(with --score-tag: sweep sweepval only)")
    ap.add_argument("--test-set", default="paper_varexc")
    ap.add_argument("--main-run", default=None, help="default t25_main_N2000_s123 (T27: t27_main_N2000_s123)")
    ap.add_argument("--main-group", default=None, help="default t25_main_N2000 (T27: t27_main_N2000)")
    ap.add_argument("--ckpt", default="best_model")
    ap.add_argument("--variant", default="full")
    ap.add_argument("--fig-dir", type=Path, default=None, help="write the figures here (default <results>/figures)")
    ap.add_argument("--arch-tag", default="_arch", help="arch / archshapes: the networks' scores are read from score/<test set><tag> "
                    "first (d_score --tag _arch), then from score/<test set>")
    ap.add_argument("--arch-seed", type=int, default=123, help="archshapes: the training seed whose networks are drawn")
    ap.add_argument("--score-tag", default="", help="sweep / sweepval: read the sweep's tables from score/<test set><tag> and "
                    "score/val<tag> (d_score --tag; e.g. _s123_127 = seeds 123-127 only) and save as fig_sweep<tag> / "
                    "fig_sweep_validation<tag>; the main network's star still comes from score/<test set>")
    ap.add_argument("--plain-stems", action="store_true", help="with --score-tag: save the sweep figures as fig_sweep / "
                    "fig_sweep_validation (no tag in the file name), e.g. into outputs/figures")
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--results", choices=["T25", "T27"], default="T25",
                    help="T27: the T27 networks' tables and figures, results/T27_downstream_orient")
    a = ap.parse_args()
    stem_tag = "" if a.plain_stems else a.score_tag
    D.set_mock(a.mock)
    if a.results == "T27":                                   # T27 (2026-12-02)
        return main_t27(a, stem_tag)
    a.main_run = a.main_run or "t25_main_N2000_s123"
    a.main_group = a.main_group or "t25_main_N2000"
    if a.which is None:
        a.which = ["sweep", "sweepval"] if a.score_tag else ["loss", "perf", "sweep", "sweepval", "ec04", "sparse", "layouts",
                                                             "decomp", "finetune", "robust", "shapes"]
    global _FIG_DIR
    _FIG_DIR = (D.REPO / a.fig_dir if not a.fig_dir.is_absolute() else a.fig_dir) if a.fig_dir else None
    R = D.results_root()
    score = R / "score" / a.test_set
    sweep_groups = [f"t25_sweep_N{n}" for n in D.SWEEP_N]
    ec04_arms = {"full (802-d)": f"t25_sweep_N{D.EC04_N}", "real + orient. (402-d)": "t25_ec04_real_orient_N600",
                 "magnitude + orient. (402-d)": "t25_ec04_mag_orient_N600", "orientation (2-d)": "t25_ec04_orient_N600"}
    sparse_group, robust_group, loss_run, perf_run = a.main_group, a.main_group, D.T25_RUNS / a.main_run, a.main_run
    ft_dir, levels = R / "finetune", list(range(1, 13))
    if a.mock and (D.T25_MOCK_RUNS / "t25m_sweep_v2_N100_s123").exists():      # the T25 mock networks
        sweep_groups = ["t25m_sweep_v2_N100"]
        a.main_group = sparse_group = robust_group = "t25m_main_v2_N100"
        ec04_arms = {"full (802-d)": "t25m_sweep_v2_N100", "real + orient. (402-d)": "t25m_ec04_real_orient_v2_N100",
                     "magnitude + orient. (402-d)": "t25m_ec04_mag_orient_v2_N100", "orientation (2-d)": "t25m_ec04_orient_v2_N100"}
        loss_run = D.T25_MOCK_RUNS / "t25m_main_v2_N100_s123"
        perf_run = a.main_run = "t25m_main_v2_N100_s123"
        levels = [2, 4]
    elif a.mock:
        sweep_groups = ["ec_t22_K1_cohorient_signinv_N600", "t25m_ec04_real_orient_N100"]
        a.main_group = sparse_group = robust_group = "ec_t22_K1_cohorient_signinv_N600"
        ec04_arms = {"full (802-d)": "ec_t22_K1_cohorient_signinv_N600", "real + orient. (402-d)": "t25m_ec04_real_orient_N100",
                     "orientation (2-d)": "ec_t22_K1_orient_signinv_N600"}
        loss_run, perf_run, levels = D.EC_RUNS / "ec_t22_K1_cohorient_signinv_N600_s123", "ec_t22_K1_cohorient_signinv_N600_s123", [2, 4]
    sel = set(a.which)
    arch_dir = R / "score" / f"{a.test_set}{a.arch_tag}"
    if "arch" in sel:
        fig_arch_inputs(arch_dir, score, arch_groups(a.mock), a.ckpt)
    if "archshapes" in sel:
        fig_arch_modeshapes(arch_dir, score, a.test_set, arch_groups(a.mock), a.arch_seed, a.ckpt)
    if "loss" in sel:
        fig_loss(loss_run)
    if "perf" in sel:
        fig_perf(score, perf_run, a.ckpt)
    if "sweep" in sel:
        fig_sweep(R / "score" / f"{a.test_set}{a.score_tag}", sweep_groups, a.main_group, a.ckpt, stem=f"fig_sweep{stem_tag}",
                  val_dir=R / "score" / f"val{a.score_tag}", main_dir=score if a.score_tag else None)
    if "sweepval" in sel:
        fig_sweep_val(R / "score" / f"val{a.score_tag}", sweep_groups, a.ckpt, stem=f"fig_sweep_validation{stem_tag}")
    if "ec04" in sel:
        fig_ec04(score, ec04_arms, a.ckpt)
    if "sparse" in sel:
        fig_sparse(R / "sparse" / a.test_set, sparse_group)
    if "layouts" in sel:
        fig_layouts(R / "sparse" / a.test_set, a.test_set, levels)
    if "decomp" in sel:
        fig_decomp(R / "decomp", group=a.main_group)
    if "finetune" in sel:
        fig_finetune(ft_dir, a.variant, group=a.main_group)
        fig_finetune_paired(ft_dir, group=a.main_group)
    if "robust" in sel:
        fig_robust(R / "robust", robust_group, a.ckpt)
    if "shapes" in sel:
        fig_modeshapes(score, a.test_set, a.main_run, a.main_group, a.ckpt)
        rep = fig_real_modeshapes(R / "decomp", a.main_run)
        fig_finetune_modeshapes(ft_dir, a.main_run, rep, a.variant, a.ckpt)
    return 0


def main_t27(a, stem_tag: str) -> int:
    """--results T27: the T27 groups (mock: the T27 mock groups), the same figure functions, results/T27_downstream_orient."""
    global _FIG_DIR
    D.use_t27_results()
    if a.which is None:
        a.which = ["sweep", "sweepval"] if a.score_tag else ["loss", "perf", "sweep", "sweepval", "sparse", "layouts", "decomp",
                                                             "finetune", "robust", "shapes"]
    _FIG_DIR = (D.REPO / a.fig_dir if not a.fig_dir.is_absolute() else a.fig_dir) if a.fig_dir else None
    R = D.results_root()
    score = R / "score" / a.test_set
    if a.mock:
        sweep_groups, main_group, main_run, mask_group = (["t27m_sweep_v2_N100"], "t27m_main_v2_N100", "t27m_main_v2_N100_s123",
                                                          "t27m_mask_v2_N20")
    else:
        sweep_groups = [f"t27_sweep_N{n}" for n in D.T27_SWEEP_N]
        main_group, main_run, mask_group = D.run_group(D.t27_main_name(123)), D.t27_main_name(123), D.run_group(D.t27_mask_name(123))
    a.main_group, a.main_run = a.main_group or main_group, a.main_run or main_run
    try:
        loss_run = D.resolve_run(a.main_run)
    except FileNotFoundError:
        loss_run = (D.T27_MOCK_RUNS if a.mock else D.T27_RUNS) / a.main_run
    ft_dir, levels = R / "finetune", list(range(1, 13))
    sel = set(a.which)
    if "loss" in sel:
        fig_loss(loss_run)
    if "perf" in sel:
        fig_perf(score, a.main_run, a.ckpt)
    if "sweep" in sel:
        fig_sweep(R / "score" / f"{a.test_set}{a.score_tag}", sweep_groups, a.main_group, a.ckpt, stem=f"fig_sweep{stem_tag}",
                  val_dir=R / "score" / f"val{a.score_tag}", main_dir=score if a.score_tag else None)
    if "sweepval" in sel:
        fig_sweep_val(R / "score" / f"val{a.score_tag}", sweep_groups, a.ckpt, stem=f"fig_sweep_validation{stem_tag}")
    if "sparse" in sel:
        fig_sparse(R / "sparse" / a.test_set, a.main_group)
        fig_sparse(R / "sparse" / a.test_set, mask_group, stem="fig_sparse_mask")
    if "layouts" in sel:
        fig_layouts(R / "sparse" / a.test_set, a.test_set, levels)
    if "decomp" in sel:
        fig_decomp(R / "decomp", group=a.main_group)
    if "finetune" in sel:
        fig_finetune(ft_dir, a.variant, group=a.main_group)
        fig_finetune_paired(ft_dir, group=a.main_group)
    if "robust" in sel:
        fig_robust(R / "robust", a.main_group, a.ckpt)
    if "shapes" in sel:
        fig_modeshapes(score, a.test_set, a.main_run, a.main_group, a.ckpt)
        rep = fig_real_modeshapes(R / "decomp", a.main_run)
        fig_finetune_modeshapes(ft_dir, a.main_run, rep, a.variant, a.ckpt)
    return 0


if __name__ == "__main__":
    sys.exit(main())
