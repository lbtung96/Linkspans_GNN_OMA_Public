"""EC-29 - equal-budget sensor-placement comparison: outer girders only vs every girder at IDENTICAL sensor counts.

    python tools/run_stage.py pipeline/d_ec29.py [--test-set paper_varexc]

No training and no inference: reads the per-structure table written by d_sparse
(results/T25_downstream/sparse/<test set>/per_sample.csv.gz, local-only; group_summary.csv and meta.json beside it).

Layouts (d_sparse): n stations per girder line, n in {1,2,3,4,5,6,8,10,12}; family `outer` = the 2 outermost girder lines
(2n sensors), family `all` = every girder line (Ng n sensors).  A pair is equal-budget when the two families hold the SAME number
of sensors k, i.e. k = 2 n_outer = Ng n_all with both n in the list; the pairs are found from the data (n_sensors), not assumed.
Ng = 2: both lines are outer, so `outer` and `all` are the same layout (verified below and written to meta.json); no comparison.
The layouts are deterministic (stations at x = L(1 - j/n)): the spread reported across structures is STRUCTURE-to-structure, not
layout-to-layout, variability.  Random layouts (d_ec29_random.py) are read when present and compared in equal_budget_vs_random.csv.

Networks: t25_main_N2000, t25_mask_v2_N2000, t25_maskflag_v2_N2000 (3 seeds each, best_model).  Per structure the 3 seeds are
averaged first; 95 % percentile bootstrap over structures within an Ng group (2000 replicates, d_common.BOOT_SEED + Ng; the same
resampled structures for outer and every girder, so the paired interval keeps the pairing); seed SD = SD (ddof 1) of the 3
per-seed group means.

Writes results/T25_downstream/sparse_ec29/<test set>/
  equal_budget.csv         one row per Ng x k x network x family (+ context rows: every node, nothing measured)
  equal_budget_paired.csv  every girder minus outer at the same k, same structures
  equal_budget_vs_random.csv  structured minus random at the same k (paired by structure; Ng 2-5), when the random summary exists
  meta.json                inputs, structures per Ng, bootstrap settings, pooled cross-check against group_summary.csv
and results/T25_downstream/figures_<test set>/fig_ec29_equal_budget.{png,pdf}.

T27 (2026-12-02): `--results T27` reads results/T27_downstream_orient/sparse/<set> and writes .../sparse_ec29/<set> and
.../figures_<set>; networks t27_main_N2000 and t27_mask_N2000 (no maskflag arm; T27_NETS).  `--mock` (with --results T27): the T27
mock groups under results/T27_downstream_orient/_mock/.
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
NGS = (3, 4, 5)
BOOT_SEED_BASE = D.BOOT_SEED
# (group, label, colour, marker): colours as in d_fig_ec30 (main = grey reference there, the primary network here)
NETS = [("t25_main_N2000", "main (dense-trained, 5000 ep.)", "#555555", "D"),
        ("t25_mask_v2_N2000", "mask-trained", "#D55E00", "s"),
        ("t25_maskflag_v2_N2000", "mask-trained + measured flag", "#009E73", "^")]
GROUPS = [g for g, *_ in NETS]
# T27 (2026-12-02): the orientation-only main network and its mask arm (no maskflag arm); mock: the T27 mock groups
T27_NETS = [("t27_main_N2000", "main (dense-trained, 5000 ep.)", "#555555", "D"),
            ("t27_mask_N2000", "mask-trained", "#D55E00", "s")]
T27_MOCK_NETS = [("t27m_main_v2_N100", "main (mock)", "#555555", "D"), ("t27m_mask_v2_N20", "mask-trained (mock)", "#D55E00", "s")]
FAM_NAME = {"outer": "outer girders", "all": "every girder"}
METRICS = ["mac_mean", *[f"mac_{m}" for m in MODES], "freq_mae_hz"]


def load(path: Path):
    """Per-structure seed-averaged metrics: {(group, variant): {'samples': [...], metric: array, 'seed': {seed: array}}}."""
    import pandas as pd
    df = pd.read_csv(path)
    df = df[df["group"].isin(GROUPS)]
    cache = {}
    n_seeds = df.groupby("group")["seed"].nunique().to_dict()
    for (grp, var), g in df.groupby(["group", "variant"]):
        samples = sorted(g["sample"].unique())
        pv = g.pivot_table(index="sample", columns="seed", values=METRICS + ["n_sensors", "n_nodes", "Ng"], aggfunc="first")
        pv = pv.loc[samples]
        ent = {"samples": samples, "Ng": pv["Ng"].iloc[:, 0].to_numpy().astype(int),
               "n_sensors": pv["n_sensors"].iloc[:, 0].to_numpy().astype(int),
               "n_nodes": pv["n_nodes"].iloc[:, 0].to_numpy().astype(int)}
        for m in METRICS:
            ent[m] = pv[m].mean(axis=1).to_numpy()                       # seed average per structure
            ent[m + "_perseed"] = pv[m].to_numpy()                        # structures x seeds
        cache[(grp, var)] = ent
    return cache, n_seeds


def boot_idx(n: int, ng: int) -> np.ndarray:
    rng = np.random.default_rng(BOOT_SEED_BASE + ng)
    return rng.integers(0, n, size=(D.BOOT_N, n))


def ci(v: np.ndarray, idx: np.ndarray) -> tuple[float, float]:
    m = v[idx].mean(axis=1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def sub(ent: dict, ng: int) -> dict:
    sel = ent["Ng"] == ng
    out = {k: (v[sel] if isinstance(v, np.ndarray) else None) for k, v in ent.items() if k != "samples"}
    out["samples"] = [s for s, f in zip(ent["samples"], sel) if f]
    return out


def cell_row(ng: int, k, grp: str, family: str, variant: str, e: dict, idx: np.ndarray, extra: dict) -> dict:
    n = len(e["samples"])
    frac = e["n_sensors"] / e["n_nodes"]
    r = {"Ng": ng, "k_sensors": k, "network": grp, "family": family, "variant": variant, "n_structures": n,
         "n_seeds": e["mac_mean_perseed"].shape[1], "n_nodes_mean": float(e["n_nodes"].mean()),
         "n_nodes_min": int(e["n_nodes"].min()), "n_nodes_max": int(e["n_nodes"].max()),
         "sensor_fraction_mean": float(frac.mean()), "sensor_fraction_min": float(frac.min()),
         "sensor_fraction_max": float(frac.max())}
    r.update(extra)
    for m in METRICS:
        v = e[m]
        r[m] = float(v.mean())
        if m in ("mac_mean", "freq_mae_hz"):
            r[f"{m}_lo"], r[f"{m}_hi"] = ci(v, idx)
            r[f"{m}_seed_sd"] = D.sd(e[m + "_perseed"].mean(axis=0))
        if m == "mac_mean":
            r["mac_mean_sd_structures"] = float(v.std(ddof=1))
            r["mac_mean_p05"], r["mac_mean_p95"] = float(np.percentile(v, 5)), float(np.percentile(v, 95))
    for m in MODES:
        r[f"mac_{m}_sd_structures"] = float(e[f"mac_{m}"].std(ddof=1))
    return r


def paired_row(ng: int, k: int, grp: str, eo: dict, ea: dict, idx: np.ndarray, no: int, na: int) -> dict:
    r = {"Ng": ng, "k_sensors": k, "n_per_line_outer": no, "n_per_line_all": na, "network": grp,
         "n_structures": len(eo["samples"]), "sensor_fraction_mean": float((eo["n_sensors"] / eo["n_nodes"]).mean())}
    assert eo["samples"] == ea["samples"], "paired cells must hold the same structures"
    for m in METRICS:
        d = ea[m] - eo[m]
        r[f"d_{m}"] = float(d.mean())
        r[f"d_{m}_lo"], r[f"d_{m}_hi"] = ci(d, idx)
        # frequency error: lower is better, so "every girder wins" means a negative difference
        r[f"share_every_wins_{m}"] = float((d < 0).mean() if m == "freq_mae_hz" else (d > 0).mean())
        r[f"share_tie_{m}"] = float((d == 0).mean())
    r["d_mac_mean_seed_sd"] = D.sd((ea["mac_mean_perseed"] - eo["mac_mean_perseed"]).mean(axis=0))
    r["d_mac_mean_sd_structures"] = float((ea["mac_mean"] - eo["mac_mean"]).std(ddof=1))
    return r


def find_pairs(cache: dict, ng: int) -> list[tuple[int, int, int]]:
    """(k, n_outer, n_all) with the same number of sensors, from the stored n_sensors of every structure in the Ng group."""
    g = GROUPS[0]
    def table(fam):
        t = {}
        for (grp, var), e in cache.items():
            if grp == g and var.startswith(fam + "_n"):
                s = e["n_sensors"][e["Ng"] == ng]
                assert s.min() == s.max(), f"{var}: sensor count varies within Ng {ng}"
                t[int(s[0])] = int(var.split("_n")[1])
        return t
    to, ta = table("outer"), table("all")
    return [(k, to[k], ta[k]) for k in sorted(set(to) & set(ta))]


def random_inputs(out: Path):
    """Random-layout inputs written by d_ec29_random.py (None when absent): its group summary and the per-structure means
    (average over the 20 draws and 3 seeds, per group x Ng x k x structure)."""
    sp, pp = out / "random" / "summary_random.csv", out / "random" / "per_sample_random.csv.gz"
    if not sp.exists():
        return None
    import pandas as pd
    summ = {(int(r["Ng"]), r["network"], int(r["k_sensors"])): r for r in pd.read_csv(sp).to_dict("records")}
    per = None
    if pp.exists():
        df = pd.read_csv(pp, usecols=["sample", "Ng", "variant", "k", "group", "mac_mean", "freq_mae_hz"])
        df = df[(df["variant"] == "random") & df["group"].isin(GROUPS)]
        m = df.groupby(["group", "Ng", "k", "sample"], sort=True)[["mac_mean", "freq_mae_hz"]].mean().reset_index()
        per = {(g, int(ng), int(k)): t.set_index("sample").sort_index() for (g, ng, k), t in m.groupby(["group", "Ng", "k"])}
    return {"summary": summ, "per": per}


def vs_random_rows(cache: dict, rnd: dict) -> list[dict]:
    """Structured (outer, every girder) minus random at the same k, paired by structure.  Random per structure = mean over the
    20 draws and 3 seeds.  Ng 2 included (outer = every girder there; family `outer` only)."""
    out = []
    for ng in (2, *NGS):
        pairs = find_pairs(cache, ng)
        for grp in GROUPS:
            e0 = sub(cache[(grp, "full")], ng)
            idx = boot_idx(len(e0["samples"]), ng)
            for k, no, na in pairs:
                sm = rnd["summary"].get((ng, grp, k))
                pr = rnd["per"].get((grp, ng, k)) if rnd["per"] else None
                if sm is None or pr is None:
                    continue
                for fam, var, nl in (("outer", f"outer_n{no}", no), ("all", f"all_n{na}", na)):
                    if ng == 2 and fam == "all":
                        continue
                    e = sub(cache[(grp, var)], ng)
                    order = np.argsort(e["samples"])
                    assert list(pr.index) == [e["samples"][i] for i in order], f"Ng{ng} k{k}: random/structured structures differ"
                    r = {"Ng": ng, "k_sensors": k, "network": grp, "structured_family": fam if ng > 2 else "outer",
                         "n_per_line_structured": nl, "n_structures": len(e["samples"]), "n_draws": int(sm["n_draws"]),
                         "n_seeds": int(sm["n_seeds"]), "sensor_fraction_mean": float(sm["sensor_fraction_mean"])}
                    if ng == 2:
                        r["note"] = "Ng 2: outer = every girder (identical layout)"
                    for m, better_high in (("mac_mean", True), ("freq_mae_hz", False)):
                        st, rd = e[m][order], pr[m].to_numpy()
                        d = st - rd
                        r[f"{m}_structured"], r[f"{m}_random"] = float(st.mean()), float(rd.mean())
                        r[f"d_{m}_structured_minus_random"] = float(d.mean())
                        r[f"d_{m}_lo"], r[f"d_{m}_hi"] = ci(d, idx)
                        r[f"share_structured_wins_{m}"] = float((d > 0).mean() if better_high else (d < 0).mean())
                    # the two spreads, kept apart (from the random summary)
                    r["random_between_draw_sd_of_group_mean"] = float(sm["mac_mean_draw_sd"])        # population level
                    r["random_group_mean_p05_over_draws"] = float(sm["mac_mean_p05_draws"])
                    r["random_group_mean_p95_over_draws"] = float(sm["mac_mean_p95_draws"])
                    r["random_within_structure_draw_sd"] = float(sm["mac_mean_within_structure_draw_sd"])  # one bridge, one random layout
                    r["random_sd_over_structures"] = float(sm["mac_mean_sd_structures"])
                    r["random_seed_sd_of_group_mean"] = float(sm["mac_mean_seed_sd"])
                    out.append(r)
    return out


def figure(rows: list[dict], paired: list[dict], out: Path, test_set: str, ng2: dict, rnd: dict | None = None,
           vs: list[dict] | None = None) -> None:
    rb = {(r["Ng"], r["network"], r["family"], r["k_sensors"]): r for r in rows if r["family"] in FAM_NAME}
    pb = {(r["Ng"], r["network"], r["k_sensors"]): r for r in paired}
    ctx = {(r["Ng"], r["network"], r["family"]): r for r in rows if r["family"] in ("every_node", "nothing_measured")}
    have_r = bool(rnd and vs)
    vb = {(r["Ng"], r["network"], r["structured_family"], r["k_sensors"]): r for r in (vs or [])}
    cols = ((2,) if have_r else ()) + NGS
    nrow = 3 if have_r else 2
    with F.default_style(), plt.style.context("default"):
        fig, ax = plt.subplots(nrow, len(cols), figsize=(4.1 * len(cols) if have_r else 11.5, 4.0 * nrow if have_r else 7.6),
                               constrained_layout=True, sharey="row", squeeze=False)
        for j, ng in enumerate(cols):
            if ng > 2:
                ks = sorted({r["k_sensors"] for r in paired if r["Ng"] == ng})
            else:
                ks = sorted({r["k_sensors"] for r in (vs or []) if r["Ng"] == 2})
            lo_k, hi_k = ks[0], ks[-1]
            span = np.log(hi_k / lo_k) if hi_k > lo_k else 1.0
            a, b = ax[0, j], ax[1, j]
            for i, (g, lab, c, mk) in enumerate(NETS):
                dx = (i - 1) * 0.018                                     # dodge in log-k so the bands/markers do not overprint
                x = np.array(ks) * np.exp(dx * span)
                if ng == 2:                                              # outer = every girder: one structured line + random
                    y = np.array([vb[(2, g, "outer", k)]["mac_mean_structured"] for k in ks])
                    a.plot(x, y, color=c, ls="-", lw=1.5 if g == GROUPS[0] else 1.2, marker=mk, ms=5.0, mfc=c, mec=c, mew=1.1,
                           zorder=4 + (g == GROUPS[0]))
                else:
                    for fam, ls, filled in (("outer", "-", True), ("all", "--", False)):
                        rr = [rb[(ng, g, fam, k)] for k in ks]
                        y = np.array([r["mac_mean"] for r in rr])
                        lo = np.array([r["mac_mean_lo"] for r in rr]); hi = np.array([r["mac_mean_hi"] for r in rr])
                        a.fill_between(x, lo, hi, color=c, alpha=0.13 if fam == "outer" else 0.07, lw=0, zorder=2)
                        a.plot(x, y, color=c, ls=ls, lw=1.5 if g == GROUPS[0] else 1.2, marker=mk, ms=5.0,
                               mfc=c if filled else "white", mec=c, mew=1.1, zorder=4 + (g == GROUPS[0]))
                if have_r:
                    sm = [rnd["summary"][(ng, g, k)] for k in ks]
                    y = np.array([r["mac_mean"] for r in sm])
                    a.fill_between(x, [r["mac_mean_p05_draws"] for r in sm], [r["mac_mean_p95_draws"] for r in sm],
                                   color=c, alpha=0.30, lw=0, zorder=2)
                    a.plot(x, y, color=c, ls=":", lw=1.5, marker=mk, ms=3.6, mfc="none", mec=c, mew=0.9, zorder=3)
                e = ctx.get((ng, g, "every_node"))
                if e is not None and i == 0:
                    a.axhline(e["mac_mean"], color="#555555", lw=0.7, ls=":", zorder=1)
                    a.text(0.01, e["mac_mean"] + 0.004, "main, every node", transform=a.get_yaxis_transform(),
                           fontsize=F.FONT_LEGEND, color=F.AXIS_COLOR, va="bottom")
                if ng > 2:                                               # paired difference
                    dd = [pb[(ng, g, k)] for k in ks]
                    y = np.array([r["d_mac_mean"] for r in dd])
                    b.errorbar(x, y, yerr=[y - np.array([r["d_mac_mean_lo"] for r in dd]), np.array([r["d_mac_mean_hi"] for r in dd]) - y],
                               color=c, marker=mk, ms=5.0, lw=1.2, capsize=2.5, elinewidth=1.0, zorder=4, label=lab)
                if have_r:
                    for fam, ls, filled, off in (("outer", "-", True, 0.0), ("all", "--", False, 0.0)):
                        if ng == 2 and fam == "all":
                            continue
                        dv = [vb[(ng, g, fam, k)] for k in ks]
                        y = np.array([r["d_mac_mean_structured_minus_random"] for r in dv])
                        ax[2, j].errorbar(x, y, yerr=[y - np.array([r["d_mac_mean_lo"] for r in dv]),
                                                       np.array([r["d_mac_mean_hi"] for r in dv]) - y],
                                          color=c, ls=ls, marker=mk, ms=4.6, mfc=c if filled else "white", mec=c, mew=1.0, lw=1.1,
                                          capsize=2.2, elinewidth=0.9, zorder=4)
            b.axhline(0, color=F.INK_PRIMARY, lw=0.9, zorder=1)
            if ng == 2:
                b.text(0.5, 0.5, "outer = every girder\n(identical layouts,\nno comparison)", transform=b.transAxes, ha="center",
                       va="center", fontsize=F.FONT_LEGEND + 1, color=F.AXIS_COLOR)
            if have_r:
                ax[2, j].axhline(0, color=F.INK_PRIMARY, lw=0.9, zorder=1)
            for t_ax in ax[:, j]:
                t_ax.set_xscale("log")
                t_ax.set_xticks(ks); t_ax.set_xticklabels([str(k) for k in ks])
                t_ax.minorticks_off()
                t_ax.set_xlim(lo_k / 1.18, hi_k * 1.18)
                t_ax.grid(True, color=F.GRID_COLOR, lw=0.6); t_ax.set_axisbelow(True)
                for s in ("top", "right"):
                    t_ax.spines[s].set_visible(False)
                t_ax.tick_params(labelsize=F.FONT_TICK + 1, colors=F.AXIS_COLOR)
            # top axis: sensor fraction of the FE nodes (does not depend on the network)
            sec = a.twiny()
            sec.set_xscale("log"); sec.set_xlim(a.get_xlim())
            sec.set_xticks(ks)
            if ng > 2:
                frac = [rb[(ng, GROUPS[0], "outer", k)]["sensor_fraction_mean"] for k in ks]
                nn = rb[(ng, GROUPS[0], "outer", ks[0])]
                n_str, n_nod = nn["n_structures"], nn["n_nodes_mean"]
            else:
                s0 = rnd["summary"][(2, GROUPS[0], ks[0])]
                frac = [rnd["summary"][(2, GROUPS[0], k)]["sensor_fraction_mean"] for k in ks]
                n_str, n_nod = int(s0["n_structures"]), s0["n_nodes_mean"]
            sec.set_xticklabels([f"{100 * f:.0f} %" for f in frac])
            sec.minorticks_off()
            sec.tick_params(labelsize=F.FONT_TICK - (1 if ng == 2 else 0), colors=F.AXIS_COLOR, length=2.5)
            sec.set_xlabel("sensors as share of FE nodes (mean)", fontsize=F.FONT_LABEL, color=F.AXIS_COLOR)
            sec.spines["right"].set_visible(False)
            a.set_title(f"Ng = {ng} ({n_str} structures, {n_nod:.0f} FE nodes)", loc="left", fontsize=F.FONT_TITLE + 1, pad=36)
            ax[-1, j].set_xlabel("sensors in total, k (identical for all layouts)", fontsize=F.FONT_LABEL + 1)
            if j == 0:
                a.set_ylabel("mean MAC over 4 modes", fontsize=F.FONT_LABEL + 1)
                b.set_ylabel("MAC, every girder minus outer", fontsize=F.FONT_LABEL + 1)
                if have_r:
                    ax[2, 0].set_ylabel("MAC, structured minus random", fontsize=F.FONT_LABEL + 1)
            b.set_ylim(-0.18, 0.06)
            if ng > 2:
                b.text(0.99, 0.97, "above zero: every girder better", transform=b.transAxes, ha="right", va="top",
                       fontsize=F.FONT_LEGEND, color=F.AXIS_COLOR)
            if have_r:
                ax[2, j].text(0.99, 0.97, "above zero: structured better", transform=ax[2, j].transAxes, ha="right", va="top",
                              fontsize=F.FONT_LEGEND, color=F.AXIS_COLOR)
            for r in (pb[(ng, g, k)] for g, *_r in NETS for k in ks if ng > 2):
                if r["d_mac_mean_lo"] < -0.18:                       # off-scale point: say where it is
                    b.annotate(f"{r['d_mac_mean']:+.2f} (off scale,\nCI {r['d_mac_mean_lo']:+.2f} to {r['d_mac_mean_hi']:+.2f})",
                               xy=(r["k_sensors"], -0.18), xytext=(r["k_sensors"] * 2.3, -0.14), fontsize=F.FONT_LEGEND,
                               color="#555555", arrowprops=dict(arrowstyle="->", color="#555555", lw=0.8), va="center")
        from matplotlib.lines import Line2D
        h = [Line2D([], [], color=c, marker=mk, ms=5, lw=1.4, label=lab) for g, lab, c, mk in NETS]
        h += [Line2D([], [], color="#333333", ls="-", marker="o", ms=5, lw=1.4, label="outer girders only (Ng 2: = every girder)"),
              Line2D([], [], color="#333333", ls="--", marker="o", mfc="white", ms=5, lw=1.2, label="every girder")]
        if have_r:
            h += [Line2D([], [], color="#333333", ls=":", marker="o", mfc="none", ms=3.6, lw=1.5,
                         label="random layouts (mean; band: 5-95 % over 20 draws)")]
            fig.legend(handles=h, loc="outside lower center", ncol=3, fontsize=F.FONT_LEGEND + 1, frameon=True, framealpha=0.95,
                       edgecolor=F.AXIS_COLOR, title="colour and marker = network; line style = layout family")
        else:
            ax[0, 0].legend(handles=h, loc="lower right", fontsize=F.FONT_LEGEND + 1, frameon=True, framealpha=0.95,
                            edgecolor=F.AXIS_COLOR)
        if have_r:
            ttl = (f"EC-29: outer-girder vs every-girder vs random layouts at identical sensor counts (test set {test_set}); "
                   f"Ng = 2: outer = every girder, so structured vs random only.\n"
                   f"Seed-averaged per structure.  Structured bands and bars: 95 % bootstrap over test structures.  Random band: spread "
                   f"BETWEEN the 20 draws of the group mean (population level),\nnot what one bridge sees: the SD WITHIN a structure "
                   f"across draws is about 10x larger (equal_budget_vs_random.csv).  Row 3: paired by structure, 95 % bootstrap.")
        else:
            ttl = (f"EC-29: outer-girder vs every-girder layouts at identical sensor counts (test set {test_set}; Ng = 2 omitted: "
                   f"both layouts coincide).\nSeed-averaged per structure; bands and bars: 95 % bootstrap over test structures; "
                   f"spread across structures, not across layouts (layouts are deterministic)")
        fig.suptitle(ttl, fontsize=F.FONT_TITLE - 1 if have_r else F.FONT_TITLE + 1)
        F.save(fig, out, "fig_ec29_equal_budget")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-set", default="paper_varexc")
    ap.add_argument("--fig-dir", type=Path, default=None)
    ap.add_argument("--results", choices=["T25", "T27"], default="T25",
                    help="T27: the T27 networks, results/T27_downstream_orient/{sparse,sparse_ec29,figures_<set>}")
    ap.add_argument("--mock", action="store_true", help="the mock tables (results/<...>/_mock/)")
    a = ap.parse_args()
    D.set_mock(a.mock)
    if a.results == "T27":                                   # T27 (2026-12-02)
        global NETS, GROUPS
        D.use_t27_results()
        NETS = T27_MOCK_NETS if a.mock else T27_NETS
        GROUPS = [g for g, *_ in NETS]
    if a.test_set.startswith("T24"):
        raise SystemExit("EC-29 is run on paper_varexc only; the sealed T24 sets are not used")
    R = D.results_root()
    src = R / "sparse" / a.test_set
    cache, n_seeds = load(src / "per_sample.csv.gz")
    meta_in = __import__("json").loads((src / "meta.json").read_text(encoding="utf-8"))
    out = R / "sparse_ec29" / a.test_set
    out.mkdir(parents=True, exist_ok=True)

    rows, paired, pairs_by_ng, n_by_ng = [], [], {}, {}
    for ng in NGS:
        pairs = find_pairs(cache, ng)
        pairs_by_ng[ng] = pairs
        for grp in GROUPS:
            e0 = sub(cache[(grp, "full")], ng)
            n_by_ng[ng] = len(e0["samples"])
            idx = boot_idx(len(e0["samples"]), ng)
            for var, fam in (("full", "every_node"), ("zeros", "nothing_measured")):
                e = sub(cache[(grp, var)], ng)
                rows.append(cell_row(ng, "", grp, fam, var, e, idx, {}))
            for k, no, na in pairs:
                eo, ea = sub(cache[(grp, f"outer_n{no}")], ng), sub(cache[(grp, f"all_n{na}")], ng)
                rows.append(cell_row(ng, k, grp, "outer", f"outer_n{no}", eo, idx, {"n_per_line": no, "n_lines": 2}))
                rows.append(cell_row(ng, k, grp, "all", f"all_n{na}", ea, idx, {"n_per_line": na, "n_lines": ng}))
                paired.append(paired_row(ng, k, grp, eo, ea, idx, no, na))
    D.write_csv(out / "equal_budget.csv", rows)
    D.write_csv(out / "equal_budget_paired.csv", paired)

    # Ng = 2: outer and every girder are the same layout
    ng2 = {}
    for grp in GROUPS:
        diffs, same_n = [], True
        for lv in (1, 2, 3, 4, 5, 6, 8, 10, 12):
            eo, ea = sub(cache[(grp, f"outer_n{lv}")], 2), sub(cache[(grp, f"all_n{lv}")], 2)
            same_n &= bool(np.array_equal(eo["n_sensors"], ea["n_sensors"]))
            diffs.append(float(np.abs(eo["mac_mean"] - ea["mac_mean"]).max()))
        ng2[grp] = {"same_sensor_counts": same_n, "max_abs_mac_diff_outer_vs_all": max(diffs)}

    # cross-check: Ng-pooled numbers vs d_sparse group_summary.csv (stratified, seed-averaged mean over all structures)
    gs = {(r["group"], r["variant"]): r for r in D.read_csv(src / "group_summary.csv")}
    chk, worst = [], 0.0
    for grp in GROUPS:
        for var in sorted({v for (g, v) in cache if g == grp}):
            e = cache[(grp, var)]
            for c in ("mac_mean", "freq_mae_hz", *[f"mac_{m}" for m in MODES]):
                d = abs(float(e[c].mean()) - float(gs[(grp, var)][c]))
                worst = max(worst, d)
            lo, hi = D.strat_boot(e["mac_mean"], e["Ng"])
            worst_ci = max(abs(lo - float(gs[(grp, var)]["mac_mean_lo"])), abs(hi - float(gs[(grp, var)]["mac_mean_hi"])))
            chk.append(worst_ci)
    # also recompute pooled means FROM the written csv (n-weighted over Ng 2..5 is not possible without Ng = 2 rows, so the
    # Ng 3-5 cells are re-pooled with the Ng = 2 groups taken from the cache)
    repool = 0.0
    for grp in GROUPS:
        for fam in ("outer", "all"):
            for lv in (1, 2, 3, 4, 5, 6, 8, 10, 12):
                var = f"{fam}_n{lv}"
                e = cache[(grp, var)]
                tot = 0.0
                for ng in (2, 3, 4, 5):
                    if ng == 2:
                        tot += sub(e, 2)["mac_mean"].sum()
                    else:
                        cell = [r for r in rows if r["Ng"] == ng and r["network"] == grp and r["variant"] == var]
                        if cell:
                            tot += cell[0]["mac_mean"] * cell[0]["n_structures"]
                        else:                                          # level not part of an equal-budget pair: from the cache
                            tot += sub(e, ng)["mac_mean"].sum()
                repool = max(repool, abs(tot / len(e["mac_mean"]) - float(gs[(grp, var)]["mac_mean"])))
    cross = {"max_abs_diff_pooled_mean_vs_group_summary_all_metrics_all_variants": worst,
             "max_abs_diff_stratified_bootstrap_ci_vs_group_summary": float(max(chk)),
             "max_abs_diff_repooled_from_written_cells_mac_mean": repool,
             "note": "group_summary rows are the seed-averaged mean over all structures; CI recomputed with d_common.strat_boot"}

    D.write_json(out / "meta.json", {
        "stage": "pipeline/d_ec29.py (EC-29 equal-budget sensor placement)", "test_set": a.test_set,
        "inputs": [str((src / "per_sample.csv.gz").relative_to(D.REPO)), str((src / "group_summary.csv").relative_to(D.REPO)),
                   str((src / "meta.json").relative_to(D.REPO))],
        "networks": GROUPS, "ckpt": meta_in.get("ckpt"), "seeds_per_network": n_seeds, "label_set": meta_in.get("label_set"),
        "layout_families": ["outer (2 outermost girder lines, 2n sensors)", "all (every girder line, Ng n sensors)"],
        "layouts_deterministic": True,
        "variability_note": "SD and 5-95 % range are across test structures; layouts are deterministic, so there is no "
                            "layout-to-layout variability in this stage (no random or optimised layouts, by decision)",
        "n_structures_per_Ng": {str(k): v for k, v in n_by_ng.items()},
        "equal_budget_pairs_per_Ng": {str(ng): [{"k": k, "n_per_line_outer": no, "n_per_line_all": na} for k, no, na in p]
                                      for ng, p in pairs_by_ng.items()},
        "Ng2": {"outer_equals_all": True, "checks": ng2, "comparison": "skipped (identical layouts)"},
        "bootstrap": f"structures within each Ng, {D.BOOT_N} replicates, rng seed d_common.BOOT_SEED + Ng = {BOOT_SEED_BASE} + Ng, "
                     "percentile 95 %; one index matrix per Ng shared by outer, every girder and the paired difference",
        "seed_sd": "SD (ddof 1) of the per-seed group means over the 3 seeds",
        "sensor_fraction": "k / FE nodes per structure (mean, min, max over the Ng group); girder-line node count is not in "
                           "the per-structure table and is not reported",
        "paired_win_share": "share of structures where every girder beats outer (MAC higher; frequency error lower)",
        "cross_check": cross})
    print(f"  wrote {out}/equal_budget.csv ({len(rows)} rows), equal_budget_paired.csv ({len(paired)} rows), meta.json", flush=True)
    print(f"  cross-check vs group_summary.csv: max |diff| mean metrics {worst:.2e}, bootstrap CI {max(chk):.2e}, "
          f"repooled {repool:.2e}", flush=True)
    print(f"  Ng = 2: {ng2}", flush=True)

    fig_dir = a.fig_dir or (R / f"figures_{a.test_set}")
    fig_dir = fig_dir if fig_dir.is_absolute() else D.REPO / fig_dir
    rnd = random_inputs(out)
    vs = None
    if rnd is not None and rnd["per"] is not None:
        vs = vs_random_rows(cache, rnd)
        D.write_csv(out / "equal_budget_vs_random.csv", vs)
        print(f"  wrote {out}/equal_budget_vs_random.csv ({len(vs)} rows)", flush=True)
    else:
        print("  random layouts not found (run d_ec29_random.py): figure without them", flush=True)
    figure(rows, paired, fig_dir, a.test_set, ng2, rnd, vs)
    for r in (vs or []):
        if r["network"] in (GROUPS[0], GROUPS[-1]) and r["Ng"] > 2:
            print(f"  VSRAND Ng{r['Ng']} k={r['k_sensors']:>2} {r['network']:<24} {r['structured_family']:<6} struct {r['mac_mean_structured']:.3f} "
                  f"random {r['mac_mean_random']:.3f} d {r['d_mac_mean_structured_minus_random']:+.3f} "
                  f"within-sd {r['random_within_structure_draw_sd']:.3f} between-draw-sd {r['random_between_draw_sd_of_group_mean']:.3f}", flush=True)
    for p in paired:
        if p["network"] in (GROUPS[0], GROUPS[-1]):
            print(f"  Ng{p['Ng']} k={p['k_sensors']:>2} {p['network']:<24} dMAC {p['d_mac_mean']:+.3f} "
                  f"[{p['d_mac_mean_lo']:+.3f}, {p['d_mac_mean_hi']:+.3f}] wins {p['share_every_wins_mac_mean']:.2f}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
