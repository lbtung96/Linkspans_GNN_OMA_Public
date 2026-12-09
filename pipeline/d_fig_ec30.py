"""EC-30 figure: sensor-mask training against dense training at matched sensor counts (reads existing tables only).

    python tools/run_stage.py pipeline/d_fig_ec30.py [--test-set T24_unseen_in|paper_varexc]

No training and no inference. Inputs, all written by earlier stages:
  results/T25_downstream/sparse/<test set>/group_summary.csv   (d_sparse: per network group x layout, seed mean + 95 % bootstrap)
  results/T25_downstream/decomp/summary_groups.csv, summary.csv (d_decomp: the paper's three decomposition panels)

Networks (design: results/T25_downstream/mask_arm/DESIGN.md): the matched comparator of both mask arms is the dense-trained
sweep N = 2000 network (same protocol, split draw, record, 1000 epochs); main N = 2000 (5000 epochs) is a reference only.

Writes, into results/T25_downstream/figures (or figures_paper_varexc for paper_varexc):
  fig_ec30_mask_arms.{png,pdf}   (a) MAC, outer girders; (b) MAC, every girder; (c) frequency MAE; (d) decomposition panels a/b/c
  ec30_matched_counts.csv        per network x layout: MAC (mean, per mode), frequency MAE, differences to sweep N2000 and main N2000

Decomposition panels (d_decomp.PANELS): (a) ceiling, FE frame; (b) prop_hybrid, FE frame; (c) zeroshot_hybrid, SSI frame.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import d_common as D  # noqa: E402
import d_figstyle as F  # noqa: E402

plt = F.plt
MODES = F.MODE_NAMES
FE_FRAME, SSI_FRAME = "FE target, all FE nodes", "SSI, sensor nodes"

COMPARATOR, REFERENCE = "t25_sweep_N2000", "t25_main_N2000"
# (group, legend label, colour (Okabe-Ito), marker, linewidth, linestyle)
NETS = [
    (COMPARATOR, "dense-trained, 1000 ep. (comparator)", "#0072B2", "o", 1.8, "-"),
    ("t25_mask_v2_N2000", "mask-trained", "#D55E00", "s", 1.5, "-"),
    ("t25_maskflag_v2_N2000", "mask-trained + measured flag", "#009E73", "^", 1.5, "-"),
    (REFERENCE, "dense-trained, 5000 ep. (reference)", "#555555", "D", 1.0, "--"),
]
STYLE = {g: (lab, c, mk, lw, ls) for g, lab, c, mk, lw, ls in NETS}
DECOMP_PANELS = (("a", "ceiling", FE_FRAME, "(a) Simulated,\nevery node\nvs FE target"),
                 ("b", "prop_hybrid", FE_FRAME, "(b) Simulated sensors\n+ propagation\nvs FE target"),
                 ("c", "zeroshot_hybrid", SSI_FRAME, "(c) Measured sensors\n+ propagation\nvs SSI"))


def _f(r: dict, k: str) -> float:
    return float(r[k])


def _lvl(r: dict) -> int:
    return int(r["level"][1:])


def write_table(rows: list[dict], out: Path) -> list[dict]:
    by = {(r["group"], r["variant"]): r for r in rows}
    cols = ["mac_mean", "mac_mean_lo", "mac_mean_hi", "mac_mean_seed_sd", *[f"mac_{m}" for m in MODES],
            "freq_mae_hz", "freq_mae_hz_lo", "freq_mae_hz_hi", "freq_mae_hz_seed_sd"]
    diff_cols = ["mac_mean", *[f"mac_{m}" for m in MODES], "freq_mae_hz"]
    order = {g: i for i, (g, *_r) in enumerate(NETS)}

    def vkey(v: str):
        fam = {"zeros": 0, "outer": 1, "all": 2, "full": 3}[v.split("_")[0]]
        return fam, (int(v.split("_n")[1]) if "_n" in v else 0)

    table = []
    for g in sorted({r["group"] for r in rows if r["group"] in STYLE}, key=order.get):
        for v in sorted({r["variant"] for r in rows if r["group"] == g}, key=vkey):
            r = by[(g, v)]
            o = {"network": g, "variant": v, "family": r["family"], "level": r["level"], "n_seeds": r["n_seeds"],
                 "n_sensors_mean": r["n_sensors_mean"]}
            o.update({c: r[c] for c in cols})
            for ref, tag in ((COMPARATOR, "sweep_N2000"), (REFERENCE, "main_N2000")):
                rr = by.get((ref, v))
                for c in diff_cols:
                    o[f"d_{c}_vs_{tag}"] = (_f(r, c) - _f(rr, c)) if rr else ""
            table.append(o)
    D.write_csv(out, table)
    print(f"  wrote {out.name} ({len(table)} rows)", flush=True)
    return table


def _end_marker(ax, x: float, y: float, g: str, dx: float) -> None:
    lab, c, mk, lw, ls = STYLE[g]
    ax.scatter([x + dx], [y], marker=mk, s=34, color=c, edgecolor="white", linewidths=0.5, zorder=6, clip_on=False)


def _sparse_axis(ax, rows: list[dict], family: str | None, col: str, ylabel: str, ylim: tuple | None, title: str) -> None:
    """Lines against the measured-node count; the two bounds ('nothing measured', 'every node') as marker columns at each end."""
    by = {(r["group"], r["variant"]): r for r in rows}
    fams = [family] if family else ["outer", "all"]
    xmax = max(_f(r, "n_sensors_mean") for r in rows if r["family"] in fams)
    span = xmax
    x_none, x_all = -0.13 * span, 1.16 * span
    for g, lab, c, mk, lw, ls in NETS:
        z = by.get((g, "zeros")); full = by.get((g, "full"))
        rr = sorted([r for r in rows if r["group"] == g and r["family"] == family], key=_lvl)
        if not rr:
            continue
        x = np.array([_f(r, "n_sensors_mean") for r in rr]); y = np.array([_f(r, col) for r in rr])
        lo = np.array([_f(r, f"{col}_lo") for r in rr]); hi = np.array([_f(r, f"{col}_hi") for r in rr])
        top = g == COMPARATOR
        ax.fill_between(x, lo, hi, color=c, alpha=0.16 if top else 0.09, lw=0, zorder=2)
        ax.plot(x, y, color=c, marker=mk, ms=4.6 if g != REFERENCE else 3.4, lw=lw, ls=ls, label=lab,
                zorder=5 if top else 4, mfc=c if g != REFERENCE else "white")
        dx = ([-0.03, -0.01, 0.01, 0.03] if len(NETS) == 4 else [-0.03, 0.0, 0.03])[[n[0] for n in NETS].index(g)] * span
        if z is not None:
            _end_marker(ax, x_none, _f(z, col), g, dx)
        if full is not None:
            _end_marker(ax, x_all, _f(full, col), g, dx)
    ax.axvline(-0.05 * span, color=F.GRID_COLOR, lw=1.0, zorder=1)
    ax.axvline(1.08 * span, color=F.GRID_COLOR, lw=1.0, zorder=1)
    ticks = [x_none, *[t for t in (5, 10, 15, 20, 25, 30, 35, 40) if t <= xmax * 1.02], x_all]
    ax.set_xticks(ticks); ax.set_xticklabels(["none", *[str(int(t)) for t in ticks[1:-1]], "every\nnode"])
    ax.set_xlim(-0.2 * span, 1.24 * span)
    if ylim:
        ax.set_ylim(*ylim)
    ax.set_xlabel("measured nodes (mean over test structures)", fontsize=F.FONT_LABEL + 1)
    ax.set_ylabel(ylabel, fontsize=F.FONT_LABEL + 1)
    ax.set_title(title, loc="left", fontsize=F.FONT_TITLE + 1)
    ax.grid(True, color=F.GRID_COLOR, lw=0.6); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(labelsize=F.FONT_TICK + 1, colors=F.AXIS_COLOR)


def _decomp_axis(ax, decomp_dir: Path) -> dict:
    gs = {(r["arm"], r["frame"]): r for r in D.read_csv(decomp_dir / "summary_groups.csv")}
    seeds = {}
    for r in D.read_csv(decomp_dir / "summary.csv"):
        seeds.setdefault((r["arm"], r["frame"]), []).append(r)
    nets = [g for g, *_r in NETS if (g, FE_FRAME) in gs]
    w = 0.8 / max(len(nets), 1)
    out = {}
    for j, (g, *_r) in enumerate([n for n in NETS if n[0] in nets]):
        lab, c, mk, lw, ls = STYLE[g]
        for i, (tag, key, frame, _t) in enumerate(DECOMP_PANELS):
            r = gs[(g, frame)]
            v, sd = _f(r, key), _f(r, f"{key}_sd")
            out[(g, tag)] = (v, sd, int(r["n_seeds"]))
            x = i + (j - (len(nets) - 1) / 2) * w
            ax.bar(x, v, w * 0.92, color=c, alpha=0.85 if g != REFERENCE else 0.55, hatch="//" if g == REFERENCE else None,
                   edgecolor="white" if g != REFERENCE else c, lw=0.6, label=lab if i == 0 else None, zorder=3)
            ax.errorbar([x], [v], yerr=[sd], color=F.INK_PRIMARY, capsize=2.5, lw=1.0, zorder=5)
            sv = [_f(s, key) for s in seeds.get((g, frame), [])]
            ax.scatter([x] * len(sv), sv, s=7, color="white", edgecolor=F.INK_PRIMARY, linewidths=0.5, zorder=6)
            ax.text(x, 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=6.0, rotation=90, color="white" if g != REFERENCE else F.INK_PRIMARY,
                    zorder=7)
    ax.set_xticks(range(len(DECOMP_PANELS))); ax.set_xticklabels([p[3] for p in DECOMP_PANELS], fontsize=F.FONT_TICK + 0.5)
    ax.set_ylim(0, 1.05); ax.set_ylabel("mean MAC over 4 modes", fontsize=F.FONT_LABEL + 1)
    ax.set_title("(d) Real-bridge decomposition, n = 9 bridges", loc="left", fontsize=F.FONT_TITLE + 1)
    ax.text(0.99, 0.985, "bars: seed mean; whiskers: seed SD; dots: seeds", transform=ax.transAxes, ha="right", va="top",
            fontsize=F.FONT_LEGEND + 0.5, color=F.AXIS_COLOR)
    ax.grid(True, axis="y", color=F.GRID_COLOR, lw=0.6); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(labelsize=F.FONT_TICK + 1, colors=F.AXIS_COLOR)
    return out


def main() -> int:
    global COMPARATOR, REFERENCE, NETS, STYLE
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-set", default="T24_unseen_in")
    ap.add_argument("--results", choices=["T25", "T27"], default="T25")
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--fig-dir", type=Path, default=None, help="default: <results>/figures (figures_paper_varexc for paper_varexc)")
    a = ap.parse_args()
    if a.results == "T27":
        D.set_mock(a.mock)
        D.use_t27_results()
        if a.mock:
            COMPARATOR, REFERENCE, mask = "t27m_sweep_v2_N100", "t27m_main_v2_N100", "t27m_mask_v2_N20"
        else:
            COMPARATOR, REFERENCE, mask = "t27_sweep_N2000", "t27_main_N2000", "t27_mask_N2000"
        NETS = [(COMPARATOR, "dense-trained, 1000 ep. (comparator)", "#0072B2", "o", 1.8, "-"),
                (mask, "mask-trained", "#D55E00", "s", 1.5, "-"),
                (REFERENCE, "dense-trained, 5000 ep. (reference)", "#555555", "D", 1.0, "--")]
        STYLE = {g: (lab, c, mk, lw, ls) for g, lab, c, mk, lw, ls in NETS}
    R = D.results_root()
    sp = R / "sparse" / a.test_set / "group_summary.csv"
    rows = [r for r in D.read_csv(sp) if r["group"] in STYLE]
    if not rows:
        print(f"skip: no EC-30 groups in {sp}")
        return 0
    have = {r["group"] for r in rows}
    missing = [g for g in STYLE if g not in have]
    if missing:
        print(f"  note: networks not in {sp.name}: {missing}")
    out = a.fig_dir or (R / ("figures" if a.test_set == "T24_unseen_in" else f"figures_{a.test_set}"))
    out = out if out.is_absolute() else D.REPO / out
    out.mkdir(parents=True, exist_ok=True)
    write_table(rows, out / "ec30_matched_counts.csv")

    with F.default_style(), plt.style.context("default"):
        fig, ax = plt.subplots(2, 2, figsize=(11.0, 8.2), constrained_layout=True)
        _sparse_axis(ax[0, 0], rows, "outer", "mac_mean", "mean MAC", (0.35, 1.0), "(a) MAC, outer girders only")
        _sparse_axis(ax[0, 1], rows, "all", "mac_mean", "mean MAC", (0.35, 1.0), "(b) MAC, every girder")
        _sparse_axis(ax[1, 0], rows, "outer", "freq_mae_hz", "mean |frequency error| (Hz)", (0, None),
                     "(c) Frequency error, outer girders only")
        ax[1, 0].set_ylim(bottom=0)
        ax[0, 0].legend(loc="lower right", fontsize=F.FONT_LEGEND + 1, frameon=True, framealpha=0.95, edgecolor=F.AXIS_COLOR)
        dec = _decomp_axis(ax[1, 1], R / "decomp")
        fig.suptitle(f"EC-30: mask-trained vs dense-trained networks at matched sensor counts (test set {a.test_set}; "
                     f"lines: seed mean, bands: 95 % bootstrap over test structures)", fontsize=F.FONT_TITLE + 1.5)
        F.save(fig, out, "fig_ec30_mask_arms")
    for (g, tag), (v, sd, n) in dec.items():
        print(f"  decomp {tag} {g:<24} {v:.3f} +- {sd:.3f} (n_seeds {n})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
