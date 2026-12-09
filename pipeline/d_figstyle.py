"""Figure style and shared panels for the T25 figures (d_figures.py).

Ported from the archive's experiments/E2_training_distribution/figures/{figstyle, plot_synthetic_performance, plot_loss_curves}.py
(the previous paper's figure modules, which the archive's s10_figures drew with) so that the new figures keep their palette,
box-plus-jitter MAC panel, +-10 % frequency panel and three-panel loss-curve layout, without depending on the archive.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FixedLocator, LogLocator, NullFormatter  # noqa: E402

MODE_NAMES = ("B1", "T1", "B2", "T2")
MODE_COLORS = {"B1": "#2a78d6", "T1": "#eb6834", "B2": "#1baf7a", "T2": "#4a3aa7"}
MODE_MARKERS = {"B1": "o", "T1": "s", "B2": "^", "T2": "D"}
S1, S2 = "#2a78d6", "#eb6834"                       # two-series charts (outer / every girder; zero-shot / fine-tuned)
GRID_COLOR, AXIS_COLOR, INK_PRIMARY = "#d4d4d0", "#52514e", "#0b0b0b"
BOX_COLOR, MEDIAN_COLOR, IDENTITY_COLOR, BAND_COLOR = "#52514e", "#0b0b0b", "#0b0b0b", "#52514e"
ERROR_BAND_PERCENT, JITTER_WIDTH, JITTER_SEED = 10.0, 0.16, 123
A4_TEXT_WIDTH_IN = 170.0 / 25.4
SPLIT_COLORS = {"train": "#2a78d6", "val": "#e34948"}
TERM_COLORS = {"shape": "#4a3aa7", "freq": "#008300"}
SPLITS = (("train", "Training"), ("val", "Validation"))
TERMS = (("shape", "Mode shape"), ("freq", "Frequency"))
FONT_TICK, FONT_LABEL, FONT_TITLE, FONT_LEGEND, LINE_W = 7.0, 7.5, 8.0, 7.0, 0.8


def style_axes(ax) -> None:
    ax.grid(True, color=GRID_COLOR, linewidth=0.6, alpha=0.9)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS_COLOR)
        ax.spines[side].set_linewidth(0.9)
    ax.tick_params(colors=AXIS_COLOR, labelsize=10, width=0.9, length=4)
    for label in ax.get_xticklabels() + ax.get_yticklabels():
        label.set_color(INK_PRIMARY)


def box_overlay(ax, data, positions, colors, width=0.5, point_size=8, alpha=0.45, jitter=JITTER_WIDTH) -> None:
    """Unfilled box plot (median line) with every observation overlaid as a jittered point."""
    bp = ax.boxplot(data, positions=positions, widths=width, showfliers=False, showmeans=False, patch_artist=True)
    for patch in bp["boxes"]:
        patch.set_facecolor("none"); patch.set_edgecolor(BOX_COLOR); patch.set_linewidth(1.1); patch.set_zorder(4)
    for key in ("whiskers", "caps"):
        for line in bp[key]:
            line.set_color(BOX_COLOR); line.set_linewidth(1.1); line.set_zorder(4)
    for line in bp["medians"]:
        line.set_color(MEDIAN_COLOR); line.set_linewidth(1.6); line.set_zorder(5)
    rng = np.random.default_rng(JITTER_SEED)
    for pos, vals, col in zip(positions, data, colors):
        vals = np.asarray(vals, dtype=float)
        if vals.size:
            ax.scatter(pos + rng.uniform(-jitter, jitter, size=vals.size), vals, s=point_size, c=col, alpha=alpha,
                       linewidths=0.0, zorder=3)


def mac_panel(ax, mac: dict, title: str, ylabel: str = "MAC vs FE target", point_size: float = 8, alpha: float = 0.45) -> None:
    pos = np.arange(1, len(MODE_NAMES) + 1)
    box_overlay(ax, [mac[m] for m in MODE_NAMES], pos, [MODE_COLORS[m] for m in MODE_NAMES], point_size=point_size, alpha=alpha)
    ax.scatter(pos, [float(np.mean(mac[m])) for m in MODE_NAMES], marker="D", s=30, facecolor="white", edgecolor=MEDIAN_COLOR,
               linewidths=1.0, zorder=6)                                  # the mean, whose value is printed below
    for p, m in zip(pos, MODE_NAMES):
        ax.text(p, 0.035, "%.3f" % np.mean(mac[m]), ha="center", va="bottom", fontsize=8.5, color=INK_PRIMARY)
    ax.set_xticks(pos); ax.set_xticklabels(list(MODE_NAMES))
    ax.set_ylabel(ylabel, fontsize=11, color=INK_PRIMARY)
    ax.set_ylim(0.0, 1.05); ax.set_yticks(np.arange(0.0, 1.01, 0.2))
    ax.set_title(title, fontsize=11, color=INK_PRIMARY)
    style_axes(ax)


def freq_panel(ax, freqs: dict, limit: float, legend: bool = False, xlabel="True frequency (Hz)", point_size=9, alpha=0.65) -> None:
    line = np.array([0.0, limit])
    f = ERROR_BAND_PERCENT / 100.0
    ax.plot(line, line, "--", color=IDENTITY_COLOR, linewidth=1.2, zorder=2)
    ax.plot(line, line * (1 + f), "--", color=BAND_COLOR, linewidth=1.0, alpha=0.75, zorder=2)
    ax.plot(line, line * (1 - f), "--", color=BAND_COLOR, linewidth=1.0, alpha=0.75, zorder=2)
    for m in MODE_NAMES:
        t, p = freqs[m]
        ax.scatter(t, p, s=point_size, c=MODE_COLORS[m], alpha=alpha, linewidths=0.0, zorder=3)
    ax.set_xlabel(xlabel, fontsize=11, color=INK_PRIMARY)
    ax.set_ylabel("Predicted frequency (Hz)", fontsize=11, color=INK_PRIMARY)
    ax.set_xlim(0.0, limit); ax.set_ylim(0.0, limit); ax.set_aspect("equal", adjustable="box")
    style_axes(ax)
    if legend:
        h = [Line2D([], [], marker="o", linestyle="none", markersize=5.5, markerfacecolor=MODE_COLORS[m],
                    markeredgecolor="none", label=m) for m in MODE_NAMES]
        h += [Line2D([], [], linestyle="--", color=IDENTITY_COLOR, linewidth=1.2, label=r"$\pm$0%"),
              Line2D([], [], linestyle="--", color=BAND_COLOR, linewidth=1.0, alpha=0.75, label=r"$\pm$10%")]
        lg = ax.legend(handles=h, loc="upper left", frameon=True, fontsize=9, framealpha=0.95, edgecolor=BAND_COLOR)
        lg.get_frame().set_linewidth(0.7)


def save(fig, out_dir: Path, stem: str, dpi: int = 300) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    png = out_dir / f"{stem}.png"
    fig.savefig(png, dpi=dpi, bbox_inches="tight", facecolor="white")
    fig.savefig(out_dir / f"{stem}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  wrote {png.name} / {stem}.pdf", flush=True)
    return png


def default_style():
    """What the old figure scripts ran under: matplotlib's defaults, TrueType fonts in the PDF."""
    return plt.rc_context({"pdf.fonttype": 42, "ps.fonttype": 42})


# ---------------------------------------------------------------- loss curves (the old fig1c, one row)
def load_history(run_dir: Path) -> dict:
    with (Path(run_dir) / "training_history.csv").open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    h = {k: np.array([float(r[k]) for r in rows]) for k in rows[0] if k.startswith(("epoch", "train_loss", "val_loss"))}
    cfg = json.loads((Path(run_dir) / "config.json").read_text(encoding="utf-8"))
    lam = float(cfg["freq_loss_weight"])
    for split in ("train", "val"):
        total = h[f"{split}_loss_total"]
        err = float(np.max(np.abs(total - (h[f"{split}_loss_shape"] + lam * h[f"{split}_loss_freq"])) / total))
        if err > 1e-6:
            raise RuntimeError(f"{Path(run_dir).name}: {split} total is not shape + {lam} * freq (rel. error {err:.2e})")
    h["lambda"] = lam
    return h


def _loss_style(ax, ylim, n_epochs: int, show_y: bool) -> None:
    ax.set_yscale("log"); ax.set_ylim(*ylim); ax.set_xlim(-0.016 * n_epochs, 1.016 * n_epochs)
    ax.xaxis.set_major_locator(FixedLocator([0, n_epochs // 2, n_epochs]))
    ax.yaxis.set_major_locator(LogLocator(base=10))
    ax.yaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10) * 0.1))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.grid(True, which="major", color="#e1e0d9", linewidth=0.6); ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS_COLOR); ax.spines[side].set_linewidth(0.6)
    ax.tick_params(which="both", colors=AXIS_COLOR, labelcolor=INK_PRIMARY, labelsize=FONT_TICK, width=0.6, pad=1.5,
                   labelbottom=True, labelleft=show_y)
    ax.tick_params(which="major", length=2.5); ax.tick_params(which="minor", length=1.4)
    ax.set_xlabel("Epoch", fontsize=FONT_LABEL, color=INK_PRIMARY, labelpad=1.5)
    if show_y:
        ax.set_ylabel("Loss", fontsize=FONT_LABEL, color=INK_PRIMARY, labelpad=1.5)


def loss_curves(h: dict, out_dir: Path, stem: str, mark_best: dict | None = None) -> None:
    """(a) total loss, train vs validation; (b) training loss by term; (c) validation loss by term; one log scale."""
    n = int(h["epoch"].size)
    vals = [h[f"{s}_loss_{t}"] for s in ("train", "val") for t in ("total", "shape", "freq")]
    ylim = (min(float(v.min()) for v in vals) / 1.6, max(float(v.max()) for v in vals) * 1.6)
    titles = ("(a) Total loss", "(b) Training loss by term", "(c) Validation loss by term")
    width = A4_TEXT_WIDTH_IN
    left, right, gap, top, title_h, bottom = 0.50, 0.26, 0.24, 0.04, 0.19, 0.34
    ax_w = (width - left - right - 2 * gap) / 3
    ax_h = ax_w * 0.62
    height = top + title_h + ax_h + bottom
    with default_style(), plt.style.context("default"), plt.rc_context({"pdf.fonttype": 42}):
        fig = plt.figure(figsize=(width, height))
        axes = [fig.add_axes([(left + c * (ax_w + gap)) / width, bottom / height, ax_w / width, ax_h / height]) for c in range(3)]
        for key, label in SPLITS:
            axes[0].plot(h["epoch"], h[f"{key}_loss_total"], color=SPLIT_COLORS[key], lw=LINE_W, label=label, zorder=3)
        for ax, split in ((axes[1], "train"), (axes[2], "val")):
            for key, label in TERMS:
                ax.plot(h["epoch"], h[f"{split}_loss_{key}"], color=TERM_COLORS[key], lw=LINE_W, label=label, zorder=3)
        if mark_best:
            for name, ep in mark_best.items():
                axes[0].axvline(ep, color=AXIS_COLOR, lw=0.5, ls=":", zorder=1)
        for c, ax in enumerate(axes):
            _loss_style(ax, ylim, n, c == 0)
            ax.set_title(titles[c], fontsize=FONT_TITLE, color=INK_PRIMARY, loc="left", pad=3)
            leg = ax.legend(loc="upper right", fontsize=FONT_LEGEND, frameon=True, fancybox=False, handlelength=1.6,
                            handletextpad=0.5, borderpad=0.35, labelspacing=0.25, borderaxespad=0.3)
            leg.get_frame().set_edgecolor("#d4d4d0"); leg.get_frame().set_linewidth(0.5)
        save(fig, out_dir, stem, dpi=600)


# ---------------------------------------------------------------- mode-shape grids (the archive's s10 fig8 / fig13 / fig15)
# Ported from the archive's Final_results_for_paper/pipeline/s10_figures.py (draw_modeshapes_2x2, draw_real_modeshapes) and
# the previous paper's experiments/E2_training_distribution/figures/{figstyle.mode_shape_cmap, plot_representative_modeshapes
# (_style, NODE_EDGE, fonts)} - the same geometry, colormap and labelling, without importing the archive.
from matplotlib.cm import ScalarMappable  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, Normalize  # noqa: E402
from matplotlib.ticker import MultipleLocator  # noqa: E402

MODE_SHAPE_CMAP = LinearSegmentedColormap.from_list("mode_shape_bwr", ["#3B4CC0", "#FFFFFF", "#B40426"], N=256)
NODE_EDGE = "#333333"
FONT_HEAD, FONT_ROW, HOLLOW = 8.0, 8.5, "#e1e0d9"


def _shape_style(ax, show_x: bool, show_y: bool) -> None:
    ax.set_aspect("equal", adjustable="box")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS_COLOR); ax.spines[side].set_linewidth(0.6)
    ax.xaxis.set_major_locator(MultipleLocator(5)); ax.yaxis.set_major_locator(MultipleLocator(5))
    ax.tick_params(colors=AXIS_COLOR, labelcolor=INK_PRIMARY, labelsize=FONT_TICK, width=0.6, length=2.2, pad=1.5,
                   labelbottom=show_x, labelleft=show_y)
    if show_x:
        ax.set_xlabel("$x$ (m)", fontsize=FONT_LABEL, color=INK_PRIMARY, labelpad=1.5)
    if show_y:
        ax.set_ylabel("$y$ (m)", fontsize=FONT_LABEL, color=INK_PRIMARY, labelpad=1.5)


def _node_size(xy: np.ndarray, ax_w: float, span: float) -> float:
    dist = np.sqrt(((xy[:, None, :] - xy[None, :, :]) ** 2).sum(-1))
    np.fill_diagonal(dist, np.inf)
    return float(np.clip(0.88 * float(np.median(dist.min(axis=1))) * ax_w / span * 72.0, 2.5, 9.0)) ** 2


def _colorbar(fig, x: float, y: float, w: float, h: float) -> None:
    cax = fig.add_axes([x, y, w, h])
    cb = fig.colorbar(ScalarMappable(Normalize(-1.0, 1.0), MODE_SHAPE_CMAP), cax=cax, ticks=[-1.0, -0.5, 0.0, 0.5, 1.0])
    cb.outline.set_linewidth(0.5); cb.outline.set_edgecolor(AXIS_COLOR)
    cb.ax.tick_params(labelsize=FONT_TICK, colors=AXIS_COLOR, labelcolor=INK_PRIMARY, width=0.6, length=2.2)
    cb.set_label("Normalised amplitude", fontsize=FONT_LABEL, color=INK_PRIMARY, labelpad=3)


def modeshapes_2x2(xy: np.ndarray, target: np.ndarray, pred: np.ndarray, macs: dict, out_dir: Path, stem: str,
                   note: str | None = None, width: float = A4_TEXT_WIDTH_IN) -> None:
    """s10's draw_modeshapes_2x2: (FE target, GNN prediction) pairs, the modes as a 2 x 2 grid of blocks (B1 T1 / B2 T2),
    170 mm wide; fields max-abs normalised by the caller; the MAC printed above each prediction."""
    pad = 0.6
    u0, u1 = xy[:, 0].min() - pad, xy[:, 0].max() + pad
    v0, v1 = xy[:, 1].min() - pad, xy[:, 1].max() + pad
    left, cbar_gap, cbar_w, right = 0.40, 0.14, 0.08, 0.64
    in_gap, pair_gap, row_gap, top, bottom = 0.10, 0.30, 0.26, 0.36, 0.40 + (0.22 if note else 0.0)
    ax_w = (width - left - cbar_gap - cbar_w - right - 2 * in_gap - pair_gap) / 4
    ax_h = ax_w * (v1 - v0) / (u1 - u0)
    grid_h = 2 * ax_h + row_gap
    height = top + grid_h + bottom
    size = _node_size(xy, ax_w, u1 - u0)
    with default_style(), plt.style.context("default"):
        fig = plt.figure(figsize=(width, height))
        for k, mode in enumerate(MODE_NAMES):
            r, g = divmod(k, 2)
            y_in = height - top - (r + 1) * ax_h - r * row_gap
            for c, (head, field) in enumerate((("FE target", target), ("GNN prediction", pred))):
                x_in = left + g * (2 * ax_w + in_gap + pair_gap) + c * (ax_w + in_gap)
                ax = fig.add_axes([x_in / width, y_in / height, ax_w / width, ax_h / height])
                ax.scatter(xy[:, 0], xy[:, 1], c=field[:, k], cmap=MODE_SHAPE_CMAP, vmin=-1.0, vmax=1.0, s=size,
                           edgecolors=NODE_EDGE, linewidths=0.25, zorder=2)
                ax.set_xlim(u0, u1); ax.set_ylim(v0, v1)
                _shape_style(ax, show_x=(r == 1), show_y=(g == 0 and c == 0))
                if r == 0:
                    ax.text(0.5, 1.0 + 0.18 / ax_h, head, transform=ax.transAxes, ha="center", va="bottom",
                            fontsize=FONT_HEAD, color=INK_PRIMARY, fontweight="bold")
                if c == 0:
                    ax.text(0.0, 1.0 + 0.035 / ax_h, mode, transform=ax.transAxes, ha="left", va="bottom",
                            fontsize=FONT_ROW, fontweight="bold", color=INK_PRIMARY)
                else:
                    ax.text(1.0, 1.0 + 0.035 / ax_h, "MAC = %.3f" % macs[mode], transform=ax.transAxes, ha="right",
                            va="bottom", fontsize=FONT_TICK, color=INK_PRIMARY)
        _colorbar(fig, (width - right - cbar_w) / width, (height - top - grid_h) / height, cbar_w / width, grid_h / height)
        if note:
            fig.text(left / width, 0.04 / height, note, ha="left", va="bottom", fontsize=6.5, color=AXIS_COLOR)
        save(fig, out_dir, stem, dpi=600)


def real_modeshapes(r: dict, cases: list, out_dir: Path, stem: str, note: str | None = None) -> None:
    """s10's draw_real_modeshapes for one bridge: rows B1..T2; columns FE target, SSI at the sensor nodes (the FE nodes
    hollow), then one prediction per case over the FE nodes with its MAC vs SSI (sensor nodes) and vs the FE target.
    r: {"xy", "xy_sens", "target", "ssi", "pred": {case: (n_fe, 4)}, "mac": {case: {mode: (fe, ssi)}}};
    cases: [(key, column head)]."""
    xy, xs = r["xy"], r["xy_sens"]
    both = np.vstack([xy, xs])
    pad = 0.6
    u0, u1 = both[:, 0].min() - pad, both[:, 0].max() + pad
    v0, v1 = both[:, 1].min() - pad, both[:, 1].max() + pad
    cols = [("FE target", "target", None), ("SSI\n(sensor nodes)", "ssi", None)] + [(h, "pred", v) for v, h in cases]
    left, cbar_gap, cbar_w, right = 0.58, 0.14, 0.08, 0.64
    in_gap, group_gap, row_gap, bottom = 0.10, 0.16, 0.36, 0.40 + (0.22 if note else 0.0)
    top = 0.30 + 0.25
    width = A4_TEXT_WIDTH_IN
    ax_w = (width - left - cbar_gap - cbar_w - right - (len(cols) - 1) * in_gap - group_gap) / len(cols)
    ax_h = ax_w * (v1 - v0) / (u1 - u0)
    grid_h = len(MODE_NAMES) * ax_h + (len(MODE_NAMES) - 1) * row_gap
    height = top + grid_h + bottom
    size = _node_size(xy, ax_w, u1 - u0)
    kw = dict(cmap=MODE_SHAPE_CMAP, vmin=-1.0, vmax=1.0, s=size, edgecolors=NODE_EDGE, linewidths=0.25, zorder=2)
    with default_style(), plt.style.context("default"):
        fig = plt.figure(figsize=(width, height))
        for i, mode in enumerate(MODE_NAMES):
            y_in = height - top - (i + 1) * ax_h - i * row_gap
            for c, (head, key, v) in enumerate(cols):
                x_in = left + c * (ax_w + in_gap) + (group_gap if c >= 2 else 0.0)
                ax = fig.add_axes([x_in / width, y_in / height, ax_w / width, ax_h / height])
                if key == "ssi":
                    ax.scatter(xy[:, 0], xy[:, 1], s=size * 0.5, facecolors="none", edgecolors=HOLLOW, linewidths=0.5, zorder=1)
                    ax.scatter(xs[:, 0], xs[:, 1], c=r["ssi"][:, i], **kw)
                else:
                    field = r["target"] if key == "target" else r["pred"][v]
                    ax.scatter(xy[:, 0], xy[:, 1], c=field[:, i], **kw)
                ax.set_xlim(u0, u1); ax.set_ylim(v0, v1)
                _shape_style(ax, show_x=(i == len(MODE_NAMES) - 1), show_y=(c == 0))
                if i == 0:
                    ax.text(0.5, 1.0 + 0.32 / ax_h, head, transform=ax.transAxes, ha="center", va="bottom", fontsize=7.0,
                            color=INK_PRIMARY, fontweight="bold")
                if v is not None:
                    fe, sv = r["mac"][v][mode]
                    ax.text(1.0, 1.0 + 0.035 / ax_h, "MAC$_{\\mathrm{SSI}}$ = %.3f" % sv, transform=ax.transAxes,
                            ha="right", va="bottom", fontsize=FONT_TICK, color=INK_PRIMARY)
                    ax.text(1.0, 1.0 + 0.165 / ax_h, "MAC$_{\\mathrm{FE}}$ = %.3f" % fe, transform=ax.transAxes,
                            ha="right", va="bottom", fontsize=FONT_TICK, color=INK_PRIMARY)
            fig.text(0.02 / width, (y_in + ax_h / 2) / height, mode, ha="left", va="center", fontsize=FONT_ROW,
                     fontweight="bold", color=INK_PRIMARY)
        _colorbar(fig, (width - right - cbar_w) / width, (height - top - grid_h) / height, cbar_w / width, grid_h / height)
        if note:
            fig.text(left / width, 0.04 / height, note, ha="left", va="bottom", fontsize=6.5, color=AXIS_COLOR)
        save(fig, out_dir, stem, dpi=600)


# ---------------------------------------------------------------- architecture x edge-input mode-shape grid (T25, 2026-11-30)
def arch_modeshapes(xy: np.ndarray, target: np.ndarray, cells: list, blocks: list, out_dir: Path, stem: str,
                    note: str | None = None, width: float = 7.4) -> None:
    """One test structure, rows B1..T2; first column the FE target, then one prediction per network, in the blocks of `blocks`
    (a header over its columns).  Same geometry, colormap, node size and labelling as real_modeshapes / modeshapes_2x2.
    cells: [(column head, field (n, 4) max-abs normalised, {mode: MAC})];  blocks: [(block head, number of columns)]."""
    pad = 0.6
    u0, u1 = xy[:, 0].min() - pad, xy[:, 0].max() + pad
    v0, v1 = xy[:, 1].min() - pad, xy[:, 1].max() + pad
    cols = [("FE target", target, None)] + [(h, f, m) for h, f, m in cells]
    left, cbar_gap, cbar_w, right = 0.50, 0.12, 0.08, 0.62
    in_gap, group_gap, row_gap, bottom = 0.06, 0.16, 0.30, 0.38 + (0.30 if note else 0.0)
    top = 0.80
    n_gaps = 1 + len(blocks) - 1                                    # after the target column and between the blocks
    ax_w = (width - left - cbar_gap - cbar_w - right - (len(cols) - 1) * in_gap - n_gaps * group_gap) / len(cols)
    ax_h = ax_w * (v1 - v0) / (u1 - u0)
    grid_h = len(MODE_NAMES) * ax_h + (len(MODE_NAMES) - 1) * row_gap
    height = top + grid_h + bottom
    size = _node_size(xy, ax_w, u1 - u0)
    kw = dict(cmap=MODE_SHAPE_CMAP, vmin=-1.0, vmax=1.0, s=size, edgecolors=NODE_EDGE, linewidths=0.25, zorder=2)
    edges = [0] + [sum(n for _, n in blocks[:i + 1]) for i in range(len(blocks))]        # block boundaries over the prediction columns
    x_of = []
    for c in range(len(cols)):
        g = 0 if c == 0 else 1 + max(i for i, e in enumerate(edges[:-1]) if c - 1 >= e)    # 0 for the target, 1.. for the blocks
        x_of.append(left + c * (ax_w + in_gap) + g * group_gap)
    with default_style(), plt.style.context("default"):
        fig = plt.figure(figsize=(width, height))
        for i, mode in enumerate(MODE_NAMES):
            y_in = height - top - (i + 1) * ax_h - i * row_gap
            for c, (head, field, macs) in enumerate(cols):
                ax = fig.add_axes([x_of[c] / width, y_in / height, ax_w / width, ax_h / height])
                ax.scatter(xy[:, 0], xy[:, 1], c=field[:, i], **kw)
                ax.set_xlim(u0, u1); ax.set_ylim(v0, v1)
                _shape_style(ax, show_x=(i == len(MODE_NAMES) - 1), show_y=(c == 0))
                if i == 0:
                    ax.text(0.5, 1.0 + 0.17 / ax_h, head, transform=ax.transAxes, ha="center", va="bottom", fontsize=6.5,
                            color=INK_PRIMARY, fontweight="bold", linespacing=1.05)
                if macs is not None:
                    ax.text(1.0, 1.0 + 0.035 / ax_h, "MAC = %.3f" % macs[mode], transform=ax.transAxes, ha="right", va="bottom",
                            fontsize=FONT_TICK - 0.5, color=INK_PRIMARY)
            fig.text(0.02 / width, (y_in + ax_h / 2) / height, mode, ha="left", va="center", fontsize=FONT_ROW, fontweight="bold",
                     color=INK_PRIMARY)
        k = 1
        for head, n in blocks:                                    # block headers over their columns, with a rule beneath
            x0, x1 = x_of[k], x_of[k + n - 1] + ax_w
            yy = (height - top + 0.52) / height
            fig.text((x0 + x1) / 2 / width, yy + 0.03 / height, head, ha="center", va="bottom", fontsize=FONT_HEAD,
                     fontweight="bold", color=INK_PRIMARY)
            fig.add_artist(Line2D([x0 / width, x1 / width], [yy, yy], color=AXIS_COLOR, linewidth=0.7))
            k += n
        _colorbar(fig, (width - right - cbar_w) / width, (height - top - grid_h) / height, cbar_w / width, grid_h / height)
        if note:
            import textwrap
            fig.text(left / width, 0.04 / height, "\n".join(textwrap.wrap(note, 120)), ha="left", va="bottom", fontsize=6.0,
                     color=AXIS_COLOR)
        save(fig, out_dir, stem, dpi=600)
