"""T26 - why some training runs do not identify the torsion modes (T1, T2).

    python tools/run_stage.py pipeline/t26_torsion.py [--workers 4] [--n-mech 60] [--no-mech] [--only REGEX]

Reads every EdgeGATConv and GraphSAGE run under runs/T25 (and runs/T26 if present) that trained on v2 labels
(run_summary.json / config.json; mock and gate runs are skipped) - the T25 runs and, once they exist, the T26 runs
(t26grid, t26nsweep, t26seedsplit).  Everything about a run (model, edge input, N, epochs, training seed, split draw,
label set, loss, node input, training pool) is read from its own files, never from its name; the name gives only a
"family" label (sweep, ec04, arch, ...).  Writes results/T26_ablation/torsion/ and the three torsion figures in
results/T26_ablation/figures/ (drawn by pipeline/t26_figures.py).

Definitions (also written into the README by the stage):

  torsion_identified   validation MAC of best_model (the run's own validation set, v2 labels, mean over the
                       structures) >= 0.8 for BOTH T1 and T2.  Fixed rule, not tuned.  The same rule on T24_unseen_in
                       where the run was scored there (column torsion_identified_T24in).  Runs that do not meet it are
                       a result: they are counted and kept in every mean, never excluded.
  validation MAC       from d_score's tables (score/val*/summary.csv, ckpt best_model); a run without such a row is
                       scored here with d_score.score_task (its own validation structures, nothing written into d_score's
                       folders; cached in val_computed.csv).
  plateau P            the no-torsion plateau, measured: median over the no-edge runs (edge mode "zero") of each run's
                       median validation shape loss over epochs >= 100.
  converged level C    median over the torsion-identified 1000-epoch runs of their minimum validation shape loss.
  threshold T          (P + C) / 2, midway between them.
  escape epoch         first epoch e at which the median of the validation shape loss over epochs e-4..e is below T
                       (a 5-epoch trailing median, so that one noisy epoch does not count).  "never" if it never happens.
  direction classes    of a directed edge src -> dst, from its stored angle theta = edge_attr_geom[:, 1] = atan2(dy, dx)
                       of dst - src (x longitudinal, y transverse; checked against coords_xy_mm): L+ (theta ~ 0), L- (180),
                       T+ (90: src on the -y side of dst), T- (270), D (any other angle: diagonals), +-10 degrees.
                       Fine classes (for variance shares): theta rounded to whole degrees.
  GraphSAGE mechanism  w = sigmoid(edge_encoder(edge_x)), the per-edge weight before EdgeWeightNorm, on n_mech validation
                       structures (n_mech/4 per girder count, the first in the run's val list).  w_<class>: mean per
                       class; eta2_dir: share of the variance of w explained by the fine direction class (1 - within /
                       total); lr_asym = |w(T+) - w(T-)| / (w(T+) + w(T-)); lr_sep = |w(T+) - w(T-)| / SD(w).
  EdgeGATConv mechanism  (1) edge embedding h_e = edge_encoder(edge_x) (shared by the three layers): emb_eta2 = share of
                       its total variance (trace) explained by the fine direction class; lr_sep = || mean h_e(T+) -
                       mean h_e(T-) || / sqrt(trace Cov h_e).  (2) per layer l and head k, from dgl EdgeGATConv
                       (get_attention=True, the network's own forward replicated and checked against model() to 1e-5):
                       attention a_ij; attn_eta2 = share of the variance of a explained by the fine direction class;
                       attn_lr = mean over destination nodes with exactly one T+ and one T- in-edge of ln(a_T+ / a_T-)
                       (a consistent left/right preference; its absolute value is the index); ee_lr = mean edge-only
                       attention logit (attn_edge . fc_edge(h_e)) on T+ minus on T-; msg_lr (per layer) = || mean
                       fc_edge(h_e)(T+) - mean (T-) || / sqrt(trace Cov fc_edge(h_e)), the edge term of the message.
                       attn_lr_max = max over layers and heads of |attn_lr|.
  lr_sep (both models) is the common left/right index: the separation of the two transverse directions in the edge
                       encoder's output, in units of that output's total SD.  It is undefined (NaN) for edge mode zero.
  first-layer norms    W1 = first Linear of the edge encoder: mean column L2 norm over the orientation inputs (the last
                       two columns of an *_orient / geom_orient input) and over the coherency inputs; and the mean over
                       edges of ||W1[:, orient] x_orient|| and ||W1[:, coherency] x_coherency|| (what each input group adds
                       to the first pre-activation), their ratio w1_orient_over_coh, and w1_dead_units_share = share of
                       the first layer's ReLU units that are inactive (pre-activation <= 0) on every one of these edges.
  constant edge output if the edge encoder's output has mean squared deviation <= 1e-12 over the edges, no edge
                       information reaches the message passing (edge_out_constant = True): lr_sep, eta2_dir, msg_lr are
                       then 0 (not NaN).  For edge mode zero (no edge input at all) they are NaN.

Outputs (results/T26_ablation/torsion/): runs.csv (one row per run: metadata, MACs, flags, curve features, mechanism),
mech_attention.csv (EdgeGATConv, per run x layer x head), identified_share.csv, escape_epochs.csv, asymmetry_assoc.csv,
seed_split.csv, thresholds.json, val_computed.csv (cache), README.md.  No per-structure table is written.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
REPO = HERE.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

MODES = ("B1", "T1", "B2", "T2")
THRESH_MAC = 0.8
PLATEAU_FROM = 100           # epochs >= this enter a no-edge run's plateau level
ESCAPE_WIN = 5               # trailing-median window of the escape rule
DIR_TOL = 10.0               # degrees around 0 / 90 / 180 / 270 for the coarse direction classes
CLASSES = ("L+", "L-", "T+", "T-", "D")
OUT = REPO / "results" / "T26_ablation" / "torsion"
FIG = REPO / "results" / "T26_ablation" / "figures"
RUN_ROOTS = (REPO / "runs" / "T25", REPO / "runs" / "T26")
SCORE_ROOTS = (REPO / "results" / "T25_downstream" / "score", REPO / "results" / "T26_ablation" / "score")
SEEDSPLIT = {"model": "edgegat", "edge": "cpsd_full_orient", "N": 600, "epochs": 1000,
             "design": [(s, 0) for s in range(123, 128)] + [(123, d) for d in range(0, 5)]}


# ------------------------------------------------------------------------------------------ run discovery
def _family(name: str) -> str:
    m = re.match(r"t2\d_(diag_amp|maskflag|mask|main|sweep|ec04|arch|t26[a-z]+|[a-z]+)", name)
    if name.startswith("t26_"):
        m2 = re.match(r"t26_([a-z0-9]+)", name)
        return m2.group(1) if m2 else "t26"
    return m.group(1) if m else "other"


def _draw_from_manifest(p: str | None) -> int | None:
    if not p:
        return None
    parent = Path(p).parent.name
    if parent.startswith("splits"):
        return 0
    m = re.match(r"draw(\d+)$", parent)
    return int(m.group(1)) if m else None


def _pool_name(root: str | None) -> str:
    if not root:
        return "?"
    p = Path(root)
    p = p.parent if p.name == "samples" else p
    parts = p.parts
    i = max((k for k, s in enumerate(parts) if s == "data"), default=-1)
    return "/".join(parts[i + 1:]) if i >= 0 else p.name


def run_meta(rd: Path) -> dict | None:
    sj, cj = rd / "run_summary.json", rd / "config.json"
    if not (sj.exists() and cj.exists() and (rd / "checkpoints" / "best_model.pt").exists()):
        return None
    s = json.loads(sj.read_text(encoding="utf-8"))
    c = json.loads(cj.read_text(encoding="utf-8"))
    po = c.get("pipeline_options") or {}
    model = s.get("arch") or ("graphsage" if "gnn_hid" in c else "edgegat")
    draw = s.get("split_draw")
    if draw is None:
        draw = _draw_from_manifest(s.get("train_manifest"))
    n = s.get("n_population")
    if n is None and s.get("n_train_samples") is not None:
        n = int(s["n_train_samples"]) + int(s.get("n_val_samples") or 0)
    return {"run": rd.name, "run_dir": str(rd), "family": s.get("kind") or _family(rd.name), "model": model,
            "edge": c.get("edge_feature_mode") or s.get("edge_feature_mode"), "N": int(n) if n is not None else None,
            "epochs": int(s.get("epochs") or c.get("n_epoch") or c.get("epochs") or 0),
            "seed": int(s.get("seed", c.get("seed"))), "split_draw": draw,
            "label_set": s.get("label_set") or po.get("label_set") or "orig",
            "shape_loss": s.get("shape_loss") or po.get("shape_loss") or "mse",
            "node_mode": s.get("node_feature_mode") or po.get("node_feature_mode") or "psd",
            "records": "pools" if (s.get("record_pools") or po.get("record_pools")) else "one",
            "pool": _pool_name(c.get("dataset_root") or c.get("phase1_dir")),
            "best_epoch": s.get("best_epoch"), "train_time_s": s.get("train_time_s")}


def discover(roots, only: str | None) -> list[dict]:
    out = []
    for root in roots:
        if not Path(root).is_dir():
            continue
        for rd in sorted(Path(root).iterdir()):
            if not rd.is_dir() or re.search(r"mock|gate", rd.name):
                continue
            if only and not re.search(only, rd.name):
                continue
            m = run_meta(rd)
            if m is None or m["label_set"] != "v2" or m["model"] not in ("edgegat", "graphsage"):
                continue
            out.append(m)
    return out


# ------------------------------------------------------------------------------------------ scores
def read_scores(roots) -> dict:
    """(run, test_set) -> best_model summary row (+ 'source' folder) from every <root>/<dir>/summary.csv."""
    import csv
    out = {}
    for root in roots:
        if not Path(root).is_dir():
            continue
        for d in sorted(Path(root).iterdir()):
            f = d / "summary.csv"
            if not f.exists():
                continue
            with open(f, newline="", encoding="utf-8") as fh:
                for r in csv.DictReader(fh):
                    if r.get("ckpt") != "best_model":
                        continue
                    key = (r["run"], r["test_set"])
                    r = dict(r, source=str(d.relative_to(REPO)))
                    if key in out and abs(float(out[key]["mac_mean"]) - float(r["mac_mean"])) > 1e-9:
                        print(f"  [warn] {key}: two different score rows ({out[key]['source']}, {r['source']}); keeping the first")
                        continue
                    out.setdefault(key, r)
    return out


def _val_task(args) -> dict:
    run_dir, label_set = args
    import d_score as DS
    res = DS.score_task((run_dir, "val", ("best_model",), label_set, None, None, False))
    rows = res["rows"]
    out = {"run": Path(run_dir).name, "n": len(rows), "ckpt_epoch": rows[0]["ckpt_epoch"] if rows else None,
           "ckpt_mtime": (Path(run_dir) / "checkpoints" / "best_model.pt").stat().st_mtime}
    for m in MODES:
        out[f"mac_{m}"] = float(np.mean([r[f"mac_{m}"] for r in rows])) if rows else float("nan")
    out["mac_mean"] = float(np.mean([out[f"mac_{m}"] for m in MODES]))
    return out


# ------------------------------------------------------------------------------------------ curves
def history(rd: Path) -> dict:
    import csv
    with open(Path(rd) / "training_history.csv", newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    return {k: np.array([float(r[k]) for r in rows]) for k in ("epoch", "val_loss_shape", "train_loss_shape", "val_loss_total")}


def plateau_level(h: dict) -> float:
    v = h["val_loss_shape"]
    return float(np.median(v[PLATEAU_FROM:] if v.size > PLATEAU_FROM + 10 else v))


def escape_epoch(h: dict, thr: float) -> int | None:
    v = h["val_loss_shape"]
    for e in range(ESCAPE_WIN - 1, v.size):
        if np.median(v[e - ESCAPE_WIN + 1:e + 1]) < thr:
            return int(h["epoch"][e])
    return None


# ------------------------------------------------------------------------------------------ mechanism
def dir_classes(theta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    deg = np.degrees(np.asarray(theta, dtype=np.float64)) % 360.0
    coarse = np.full(deg.shape, "D", dtype=object)
    for c, a in (("L+", 0.0), ("T+", 90.0), ("L-", 180.0), ("T-", 270.0)):
        d = np.abs((deg - a + 180.0) % 360.0 - 180.0)
        coarse[d <= DIR_TOL] = c
    fine = np.round(deg).astype(int) % 360
    return coarse.astype(str), fine


def eta2(x: np.ndarray, groups: np.ndarray) -> float:
    """Share of the (total, for a matrix the trace) variance of x explained by the groups."""
    x = np.asarray(x, dtype=np.float64)
    x = x[:, None] if x.ndim == 1 else x
    tot = float(((x - x.mean(0)) ** 2).sum())
    if tot <= CONST_VAR * x.shape[0]:
        return 0.0                      # constant output: direction explains nothing
    within = 0.0
    for g in np.unique(groups):
        xs = x[groups == g]
        within += float(((xs - xs.mean(0)) ** 2).sum())
    return 1.0 - within / tot


CONST_VAR = 1e-12            # an edge-encoder output whose mean squared deviation is below this is "constant"


def out_var(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    x = x[:, None] if x.ndim == 1 else x
    return float(((x - x.mean(0)) ** 2).sum(1).mean())


def lr_sep(x: np.ndarray, coarse: np.ndarray) -> float:
    """|| mean x(T+) - mean x(T-) || / sqrt(trace Cov x); 0 for a constant output (no edge information passes)."""
    x = np.asarray(x, dtype=np.float64)
    x = x[:, None] if x.ndim == 1 else x
    tot = out_var(x)
    if tot <= CONST_VAR:
        return 0.0
    if not (coarse == "T+").any() or not (coarse == "T-").any():
        return float("nan")
    d = x[coarse == "T+"].mean(0) - x[coarse == "T-"].mean(0)
    return float(np.linalg.norm(d) / np.sqrt(tot))


def has_orient(edge: str) -> bool:
    return edge == "geom_orient" or edge.endswith("_orient")


def has_coh(edge: str) -> bool:
    return edge.startswith("cpsd")


def first_layer(lin, ex: np.ndarray, edge: str) -> dict:
    W = lin.weight.detach().numpy().astype(np.float64)
    col = np.linalg.norm(W, axis=0)
    r = {"w1_in_dim": int(W.shape[1])}
    o = slice(W.shape[1] - 2, W.shape[1]) if has_orient(edge) else None
    c = slice(0, W.shape[1] - 2) if (has_orient(edge) and has_coh(edge)) else (slice(0, W.shape[1]) if has_coh(edge) else None)
    r["w1_colnorm_orient"] = float(col[o].mean()) if o else float("nan")
    r["w1_colnorm_coh"] = float(col[c].mean()) if c else float("nan")
    r["w1_contrib_orient"] = float(np.linalg.norm(ex[:, o] @ W[:, o].T, axis=1).mean()) if o else float("nan")
    r["w1_contrib_coh"] = float(np.linalg.norm(ex[:, c] @ W[:, c].T, axis=1).mean()) if c else float("nan")
    r["w1_orient_over_coh"] = r["w1_contrib_orient"] / r["w1_contrib_coh"] if (o and c) else float("nan")
    pre = ex @ W.T + lin.bias.detach().numpy().astype(np.float64)
    r["w1_dead_units_share"] = float((pre.max(axis=0) <= 0.0).mean())     # first-layer ReLU units never active on these edges
    return r


def _mech_task(args) -> dict:
    """GraphSAGE edge weights / EdgeGATConv edge embedding + attention of one run's best_model, on n_mech validation
    structures.  Returns {'run': row dict, 'att': [per layer x head rows]}."""
    run_dir, n_mech, label_set = args
    import torch
    import dgl
    import d_common as D
    import d_score as DS

    torch.set_num_threads(D.THREADS)
    rd = Path(run_dir)
    model, _fst, nstats, ck = D.load_net(rd, "best_model")
    if nstats is not None:
        raise RuntimeError(f"{rd.name}: input normalisation not supported here")
    cfg = ck["config"]
    edge = cfg["edge_feature_mode"]
    arch = D.ckpt_arch(cfg)
    mode = D.node_mode(rd, "best_model")
    files = D.label_filter(DS.val_files(rd), label_set, f"val:{rd.name}")
    files = D.spread_files(files, n_mech)
    ds = D.load_dataset(files, edge, label_set, mode, arch)
    graphs, coarse, fine = [], [], []
    for i, f in enumerate(files):
        g, _ = ds[i]
        with np.load(f, allow_pickle=True) as z:
            th = np.asarray(z["edge_attr_geom"], dtype=np.float64)[:, 1]
            ei = np.asarray(z["edge_index"])
        s, d = g.edges()
        if g.num_edges() != th.size or not (np.array_equal(s.numpy(), ei[0]) and np.array_equal(d.numpy(), ei[1])):
            raise RuntimeError(f"{rd.name} {f.name}: graph edges are not in the sample's edge_index order")
        c, fi = dir_classes(th)
        graphs.append(g); coarse.append(c); fine.append(fi)
    coarse, fine = np.concatenate(coarse), np.concatenate(fine)
    bg = dgl.batch(graphs)
    ex = bg.edata["edge_x"]
    exn = ex.numpy().astype(np.float64)
    if has_orient(edge):          # the orientation columns must be (cos, sin) of theta
        th_all = np.concatenate([np.load(f)["edge_attr_geom"][:, 1] for f in files])
        if not np.allclose(exn[:, -2:], np.column_stack([np.cos(th_all), np.sin(th_all)]), atol=1e-5):
            raise RuntimeError(f"{rd.name}: last two edge inputs are not the orientation")
    row = {"run": rd.name, "mech_n_structures": len(files), "mech_n_edges": int(ex.shape[0]),
           "ckpt_epoch": int(ck.get("epoch", -1))}
    for c in CLASSES:
        row[f"n_edges_{c}"] = int((coarse == c).sum())
    att_rows = []
    with torch.no_grad():
        if arch == "graphsage":
            lin = model.edge_encoder.net[0]
            z = model.edge_encoder(ex).squeeze(-1).numpy().astype(np.float64)
            w = 1.0 / (1.0 + np.exp(-z))
            for c in CLASSES:
                row[f"w_{c}"] = float(w[coarse == c].mean()) if (coarse == c).any() else float("nan")
            row["w_mean"], row["w_sd"] = float(w.mean()), float(w.std())
            row["edge_out_constant"] = out_var(w) <= CONST_VAR
            row["eta2_dir"] = eta2(w, fine)
            a, b = row["w_T+"], row["w_T-"]
            row["lr_asym"] = abs(a - b) / (a + b) if (a + b) > 0 else float("nan")
            row["lr_signed"] = a - b
            row["lr_sep"] = lr_sep(w, coarse)
            row["sat_lo"], row["sat_hi"] = float((w < 0.02).mean()), float((w > 0.98).mean())
        else:
            lin = model.edge_encoder.net[0]
            x = bg.ndata["x"]
            node_h = model.node_encoder(x)
            edge_h = model.edge_encoder(ex)
            eh = edge_h.numpy().astype(np.float64)
            row["edge_out_constant"] = out_var(eh) <= CONST_VAR
            row["eta2_dir"] = eta2(eh, fine)
            row["lr_sep"] = lr_sep(eh, coarse)
            d = eh[coarse == "T+"].mean(0) - eh[coarse == "T-"].mean(0) if (coarse == "T+").any() else None
            row["lr_signed"] = float(d[np.argmax(np.abs(d))]) if (d is not None and np.isfinite(row["lr_sep"])) else float("nan")
            # in-edge pairs: destination nodes with exactly one T+ and one T- in-edge
            src, dst = bg.edges()
            dst = dst.numpy()
            idx_p = {}; idx_m = {}; cnt = {}
            for e in np.where((coarse == "T+") | (coarse == "T-"))[0]:
                k = int(dst[e]); cnt[(k, coarse[e])] = cnt.get((k, coarse[e]), 0) + 1
                (idx_p if coarse[e] == "T+" else idx_m)[k] = e
            pairs = [(idx_p[k], idx_m[k]) for k in idx_p if k in idx_m and cnt[(k, "T+")] == 1 and cnt[(k, "T-")] == 1]
            pp = np.array([p for p, _ in pairs], dtype=int); pm = np.array([m for _, m in pairs], dtype=int)
            row["attn_n_pairs"] = len(pairs)
            amax = 0.0
            for li, layer in enumerate(model.layers):
                conv = layer.conv
                h_new, att = conv(bg, node_h, edge_h, get_attention=True)
                att = att.squeeze(-1).numpy().astype(np.float64)               # (E, H)
                fe = conv.fc_edge(edge_h)
                H = att.shape[1]
                fe3 = fe.view(fe.shape[0], H, -1)
                ee = (fe3 * conv.attn_edge).sum(-1).numpy().astype(np.float64)  # (E, H) edge-only attention logit
                msg = lr_sep(fe.numpy().astype(np.float64), coarse)
                for k in range(H):
                    lr = float(np.mean(np.log(att[pp, k] / att[pm, k]))) if len(pairs) else float("nan")
                    amax = max(amax, abs(lr)) if np.isfinite(lr) else amax
                    att_rows.append({"run": rd.name, "layer": li, "head": k, "attn_eta2": eta2(att[:, k], fine),
                                     "attn_lr": lr, "attn_lr_abs": abs(lr),
                                     "ee_lr": float(ee[coarse == "T+", k].mean() - ee[coarse == "T-", k].mean()),
                                     "ee_sd": float(ee[:, k].std()), "msg_lr": msg,
                                     **{f"attn_{c}": float(att[coarse == c, k].mean()) if (coarse == c).any() else float("nan")
                                        for c in CLASSES}})
                h_new = layer.proj(h_new.flatten(1))
                h_new = torch.nn.functional.elu(h_new)
                node_h = layer.norm(node_h + h_new)
            pred = model.node_decoder(node_h)
            ref = model(bg, x, ex).pred_mode_shape_abs
            if not torch.allclose(pred, ref, atol=1e-5):
                raise RuntimeError(f"{rd.name}: replicated forward differs from model() by {float((pred - ref).abs().max())}")
            row["attn_lr_max"] = amax
            row["attn_eta2_mean"] = float(np.nanmean([r["attn_eta2"] for r in att_rows]))
            row["msg_lr_mean"] = float(np.nanmean([r["msg_lr"] for r in att_rows]))
        row.update(first_layer(lin, exn, edge))
        if edge == "zero":                # no edge input at all: the indices are undefined, not 0
            for k in ("eta2_dir", "lr_sep", "lr_asym", "lr_signed", "msg_lr_mean"):
                if k in row:
                    row[k] = float("nan")
            for ar in att_rows:
                ar["msg_lr"] = float("nan"); ar["ee_lr"] = float("nan")
    return {"run": row, "att": att_rows}


# ------------------------------------------------------------------------------------------ summaries
def _f(x) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


GROUP_KEY = ("model", "edge", "N", "epochs", "shape_loss", "node_mode", "records", "pool")


def identified_share(rows: list[dict]) -> list[dict]:
    groups = {}
    for r in rows:
        groups.setdefault(tuple(r[k] for k in GROUP_KEY), []).append(r)
    out = []
    for key, rr in sorted(groups.items(), key=lambda kv: (kv[0][0], str(kv[0][1]), kv[0][2] or 0, kv[0][3], str(kv[0][4:]))):
        rr = sorted(rr, key=lambda r: (r["seed"], r["split_draw"] if r["split_draw"] is not None else -1))
        ok = [r for r in rr if r["torsion_identified"]]
        t24 = [r for r in rr if r.get("torsion_identified_T24in") in (True, False)]
        o = dict(zip(GROUP_KEY, key))
        o.update({"families": ";".join(sorted({r["family"] for r in rr})), "n_runs": len(rr),
                  "k_identified": len(ok), "k_not_identified": len(rr) - len(ok),
                  "share_identified": len(ok) / len(rr),
                  "seeds": ";".join(str(r["seed"]) for r in rr),
                  "draws": ";".join(str(r["split_draw"]) for r in rr),
                  "not_identified": ";".join(f"s{r['seed']}/d{r['split_draw']}" for r in rr if not r["torsion_identified"]),
                  "val_mac_T1_mean": float(np.mean([r["val_mac_T1"] for r in rr])),
                  "val_mac_T2_mean": float(np.mean([r["val_mac_T2"] for r in rr])),
                  "val_mac_mean_mean": float(np.mean([r["val_mac_mean"] for r in rr])),
                  "val_mac_mean_sd": float(np.std([r["val_mac_mean"] for r in rr], ddof=1)) if len(rr) > 1 else float("nan"),
                  "n_T24in_scored": len(t24), "k_identified_T24in": sum(bool(r["torsion_identified_T24in"]) for r in t24)})
        out.append(o)
    return out


def escape_table(rows: list[dict]) -> list[dict]:
    groups = {}
    for r in rows:
        groups.setdefault(tuple(r[k] for k in GROUP_KEY), []).append(r)
    out = []
    for key, rr in sorted(groups.items(), key=lambda kv: (kv[0][0], str(kv[0][1]), kv[0][2] or 0, kv[0][3], str(kv[0][4:]))):
        o = dict(zip(GROUP_KEY, key))
        for lab, sub in (("identified", [r for r in rr if r["torsion_identified"]]),
                         ("not_identified", [r for r in rr if not r["torsion_identified"]])):
            esc = [r["escape_epoch"] for r in sub if r["escape_epoch"] is not None]
            o[f"n_{lab}"] = len(sub)
            o[f"n_escaped_{lab}"] = len(esc)
            o[f"escape_median_{lab}"] = float(np.median(esc)) if esc else float("nan")
            o[f"escape_min_{lab}"] = min(esc) if esc else float("nan")
            o[f"escape_max_{lab}"] = max(esc) if esc else float("nan")
            o[f"escape_epochs_{lab}"] = ";".join(str(r["escape_epoch"]) if r["escape_epoch"] is not None else "never" for r in sub)
        out.append(o)
    return out


def assoc_table(rows: list[dict]) -> list[dict]:
    from scipy.stats import spearmanr
    out = []
    idx = {"graphsage": ("lr_sep", "lr_asym", "eta2_dir"), "edgegat": ("lr_sep", "eta2_dir", "attn_lr_max", "msg_lr_mean")}
    for model, cols in idx.items():
        for scope in ("all", "orientation inputs"):
            sub = [r for r in rows if r["model"] == model and (scope == "all" or has_orient(r["edge"]))]
            for col in cols:
                v = [(r[col], r["val_mac_torsion_min"], r["torsion_identified"]) for r in sub if np.isfinite(_f(r.get(col)))]
                if len(v) < 3:
                    continue
                a = np.array([x[0] for x in v]); m = np.array([x[1] for x in v]); ok = np.array([x[2] for x in v])
                rho, p = spearmanr(a, m)
                out.append({"model": model, "scope": scope, "index": col, "n_runs": len(v),
                            "spearman_rho_vs_min_T_mac": float(rho), "p": float(p),
                            "mean_identified": float(a[ok].mean()) if ok.any() else float("nan"),
                            "mean_not_identified": float(a[~ok].mean()) if (~ok).any() else float("nan"),
                            "min_identified": float(a[ok].min()) if ok.any() else float("nan"),
                            "max_not_identified": float(a[~ok].max()) if (~ok).any() else float("nan"),
                            "n_identified": int(ok.sum()), "n_not_identified": int((~ok).sum())})
    return out


def seed_split_table(rows: list[dict]) -> list[dict]:
    S = SEEDSPLIT
    sub = [r for r in rows if r["model"] == S["model"] and r["edge"] == S["edge"] and r["N"] == S["N"]
           and r["epochs"] == S["epochs"] and r["shape_loss"] == "signinv" and r["node_mode"] == "psd" and r["records"] == "one"
           and r["pool"].startswith("T25_pool5000")]
    have = {}
    for r in sub:
        have.setdefault((r["seed"], r["split_draw"]), []).append(r)
    out = []
    for key in sorted(set(S["design"]) | set(have)):
        s, d = key
        for r in have.get(key) or [None]:
            out.append({"seed": s, "split_draw": d, "in_design": key in S["design"],
                        "design_arm": ("draw 0 x seeds" if d == 0 else "") + (" / " if d == 0 and s == 123 else "")
                        + ("seed 123 x draws" if s == 123 else "") if key in S["design"] else "",
                        "run": r["run"] if r else "", "status": "scored" if r else "not run",
                        "torsion_identified": r["torsion_identified"] if r else "",
                        "val_mac_T1": r["val_mac_T1"] if r else "", "val_mac_T2": r["val_mac_T2"] if r else "",
                        "val_mac_mean": r["val_mac_mean"] if r else "", "escape_epoch": (r["escape_epoch"] if r["escape_epoch"] is not None else "never") if r else ""})
    return out


def write_csv(path: Path, rows: list[dict]) -> None:
    import csv
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = []
    for r in rows:
        for k in r:
            if k not in cols:
                cols.append(k)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: ("%.6g" % v if isinstance(v, float) else v) for k, v in r.items()})
    print(f"  wrote {path.relative_to(REPO)} ({len(rows)} rows)", flush=True)


def read_csv(path: Path) -> list[dict]:
    import csv
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


# ------------------------------------------------------------------------------------------ main
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-roots", nargs="+", type=Path, default=list(RUN_ROOTS))
    ap.add_argument("--score-roots", nargs="+", type=Path, default=list(SCORE_ROOTS))
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--fig-out", type=Path, default=FIG)
    ap.add_argument("--n-mech", type=int, default=60, help="validation structures per run for the mechanism measures")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--no-mech", action="store_true", help="skip the mechanism measures (c, d)")
    ap.add_argument("--only", default=None, help="regex on run names (development)")
    ap.add_argument("--threshold", type=float, default=None, help="override the escape threshold T (default: (P + C) / 2)")
    ap.add_argument("--no-figures", action="store_true")
    a = ap.parse_args()
    out = a.out
    out.mkdir(parents=True, exist_ok=True)

    runs = discover(a.run_roots, a.only)
    print(f"[t26_torsion] {len(runs)} runs (v2 labels, EdgeGATConv / GraphSAGE)", flush=True)
    scores = read_scores(a.score_roots)

    # (a) validation MAC: d_score tables, else score here (cached by checkpoint mtime)
    cache_f = out / "val_computed.csv"
    cache = {r["run"]: r for r in read_csv(cache_f)} if cache_f.exists() else {}
    todo = []
    for r in runs:
        if (r["run"], "val") in scores:
            continue
        c = cache.get(r["run"])
        mt = (Path(r["run_dir"]) / "checkpoints" / "best_model.pt").stat().st_mtime
        if c is None or abs(_f(c["ckpt_mtime"]) - mt) > 1e-3:
            todo.append(r)
    if todo:
        print(f"[t26_torsion] scoring {len(todo)} run(s) without a d_score validation row: " + ", ".join(r["run"] for r in todo), flush=True)
        with ProcessPoolExecutor(max_workers=max(1, min(a.workers, len(todo)))) as ex:
            for res in ex.map(_val_task, [(r["run_dir"], "v2") for r in todo]):
                cache[res["run"]] = res
        write_csv(cache_f, sorted(cache.values(), key=lambda r: r["run"]))

    # (b) curves
    hist = {r["run"]: history(Path(r["run_dir"])) for r in runs}

    for r in runs:
        sv = scores.get((r["run"], "val"))
        if sv is not None:
            src = sv["source"]
            r["val_ckpt_epoch"] = int(sv["ckpt_epoch"])
        else:
            sv = cache[r["run"]]
            src = str(cache_f.relative_to(REPO))
            r["val_ckpt_epoch"] = int(_f(sv["ckpt_epoch"]))
        r["val_source"] = src
        r["val_n"] = int(_f(sv["n"]))
        for m in MODES:
            r[f"val_mac_{m}"] = _f(sv[f"mac_{m}"])
        r["val_mac_mean"] = _f(sv["mac_mean"])
        r["val_mac_torsion_min"] = min(r["val_mac_T1"], r["val_mac_T2"])
        r["torsion_identified"] = bool(r["val_mac_T1"] >= THRESH_MAC and r["val_mac_T2"] >= THRESH_MAC)
        st = scores.get((r["run"], "T24_unseen_in"))
        if st is not None:
            r["T24in_mac_T1"], r["T24in_mac_T2"], r["T24in_mac_mean"] = _f(st["mac_T1"]), _f(st["mac_T2"]), _f(st["mac_mean"])
            r["torsion_identified_T24in"] = bool(r["T24in_mac_T1"] >= THRESH_MAC and r["T24in_mac_T2"] >= THRESH_MAC)
            r["T24in_source"] = st["source"]
        else:
            r["T24in_mac_T1"] = r["T24in_mac_T2"] = r["T24in_mac_mean"] = float("nan")
            r["torsion_identified_T24in"] = ""
            r["T24in_source"] = ""
        if r["best_epoch"] is not None and int(r["best_epoch"]) != r["val_ckpt_epoch"]:
            print(f"  [warn] {r['run']}: score row checkpoint epoch {r['val_ckpt_epoch']} != run_summary best_epoch {r['best_epoch']}")

    none_runs = [r for r in runs if r["edge"] == "zero"]
    plateau = {m: float(np.median([plateau_level(hist[r["run"]]) for r in none_runs if r["model"] == m]))
               for m in sorted({r["model"] for r in none_runs})}
    conv_runs = [r for r in runs if r["torsion_identified"] and r["epochs"] == 1000]
    if not none_runs and a.threshold is None:
        raise SystemExit("no no-edge (zero) run found to measure the plateau; pass --threshold")
    P = float(np.median([plateau_level(hist[r["run"]]) for r in none_runs])) if none_runs else float("nan")
    C = float(np.median([hist[r["run"]]["val_loss_shape"].min() for r in conv_runs])) if conv_runs else float("nan")
    T = a.threshold if a.threshold is not None else (P + C) / 2.0
    thr = {"plateau_P_all_no_edge_runs": P, "plateau_by_model": plateau, "n_no_edge_runs": len(none_runs),
           "converged_C": C, "n_converged_runs": len(conv_runs), "threshold_T": T,
           "threshold_rule": "override" if a.threshold is not None else "(P + C) / 2",
           "plateau_from_epoch": PLATEAU_FROM, "escape_window": ESCAPE_WIN, "mac_threshold": THRESH_MAC}
    print(f"[t26_torsion] plateau P = {P:.4f} ({plateau}), converged C = {C:.4f}, threshold T = {T:.4f}", flush=True)
    for r in runs:
        h = hist[r["run"]]
        v = h["val_loss_shape"]
        r["escape_epoch"] = escape_epoch(h, T)
        r["escaped"] = r["escape_epoch"] is not None
        r["val_shape_min"], r["val_shape_min_epoch"] = float(v.min()), int(h["epoch"][int(np.argmin(v))])
        r["val_shape_final"] = float(v[-1])
        r["val_shape_plateau_median"] = plateau_level(h)
        r["train_shape_final"] = float(h["train_loss_shape"][-1])
        r["train_shape_min"] = float(h["train_loss_shape"].min())
        r["n_epochs_hist"] = int(v.size)

    # (c, d) mechanism
    att_rows = []
    if not a.no_mech:
        print(f"[t26_torsion] mechanism measures on {a.n_mech} validation structures per run, {a.workers} workers", flush=True)
        mech = {}
        tasks = [(r["run_dir"], a.n_mech, "v2") for r in runs]
        # a fresh pool per batch of 16 runs (never max_tasks_per_child: see README, Running notes)
        for i in range(0, len(tasks), 16):
            with ProcessPoolExecutor(max_workers=max(1, min(a.workers, len(tasks[i:i + 16])))) as ex:
                for res in ex.map(_mech_task, tasks[i:i + 16]):
                    mech[res["run"]["run"]] = res["run"]
                    att_rows += res["att"]
                    print(f"    {res['run']['run']}: lr_sep {res['run'].get('lr_sep', float('nan')):.3f}  "
                          f"eta2_dir {res['run'].get('eta2_dir', float('nan')):.3f}", flush=True)
        for r in runs:
            m = dict(mech[r["run"]])
            if m.pop("ckpt_epoch") != r["val_ckpt_epoch"]:
                print(f"  [warn] {r['run']}: best_model epoch differs from the score row's")
            m.pop("run")
            r.update(m)

    rows = sorted(runs, key=lambda r: (r["model"], r["edge"], r["N"] or 0, r["epochs"], r["family"], r["seed"], r["split_draw"] or 0))
    write_csv(out / "runs.csv", [{k: v for k, v in r.items() if k != "run_dir"} for r in rows])
    if att_rows:
        write_csv(out / "mech_attention.csv", att_rows)
    write_csv(out / "identified_share.csv", identified_share(rows))
    write_csv(out / "escape_epochs.csv", escape_table(rows))
    if not a.no_mech:
        write_csv(out / "asymmetry_assoc.csv", assoc_table(rows))
    write_csv(out / "seed_split.csv", seed_split_table(rows))
    (out / "thresholds.json").write_text(json.dumps(thr, indent=1), encoding="utf-8")
    write_readme(out, rows, thr, a)
    if not a.no_figures:
        import t26_figures as TF
        TF.torsion_figures(out, a.fig_out, hist, rows, thr)
    return 0


def write_readme(out: Path, rows: list[dict], thr: dict, a) -> None:
    doc = __doc__.split("Definitions (also written into the README by the stage):")[1].split("Outputs (results")[0]
    n_ok = sum(r["torsion_identified"] for r in rows)
    L = ["# T26 - torsion identification across training runs", "",
         "Written by `pipeline/t26_torsion.py` (do not edit by hand).  Runs: every EdgeGATConv / GraphSAGE run under "
         + ", ".join(str(Path(p).relative_to(REPO)) for p in a.run_roots if Path(p).is_dir())
         + " trained on v2 labels (mock / gate runs skipped)" + (f", filter `{a.only}`" if a.only else "") + ".", "",
         f"**{len(rows)} runs; torsion identified in {n_ok}, not identified in {len(rows) - n_ok}.**  Runs that do not identify "
         "torsion are a result: they are counted, shown and kept in every mean; nothing is excluded or replaced.", "",
         "## Thresholds (measured on these runs)", "",
         f"* MAC rule: validation T1 and T2 MAC >= {THRESH_MAC} (fixed).",
         f"* No-torsion plateau P = {thr['plateau_P_all_no_edge_runs']:.4f} (median over {thr['n_no_edge_runs']} no-edge runs of "
         f"their median validation shape loss from epoch {PLATEAU_FROM}; by model: "
         + ", ".join(f"{k} {v:.4f}" for k, v in thr["plateau_by_model"].items()) + ").",
         f"* Converged level C = {thr['converged_C']:.4f} (median minimum validation shape loss of the "
         f"{thr['n_converged_runs']} torsion-identified 1000-epoch runs).",
         f"* Escape threshold T = {thr['threshold_T']:.4f} ({thr['threshold_rule']}); escape epoch = first epoch whose "
         f"{ESCAPE_WIN}-epoch trailing median validation shape loss is below T.", "",
         "## Definitions", "", "```", doc.strip("\n"), "```", "",
         "## Files", "",
         "* `runs.csv` - one row per run: metadata read from the run folder, validation MAC per mode (and source table), "
         "`torsion_identified`, the same on T24_unseen_in where scored, curve features, mechanism measures.",
         "* `mech_attention.csv` - EdgeGATConv attention measures per run x layer x head.",
         "* `identified_share.csv` - k / n runs with torsion identified per model x edge input x N x epochs x loss x node "
         "input x record pools x training pool, with the seeds / split draws of the runs that did not.",
         "* `escape_epochs.csv` - escape epochs per group, identified and not identified runs separately.",
         "* `asymmetry_assoc.csv` - Spearman correlation of each mechanism index with min(T1, T2) validation MAC, and its "
         "mean for identified / not identified runs (per model; all runs and runs with an orientation input).",
         "* `seed_split.csv` - the t26seedsplit design (EdgeGATConv, coherency + orientation, N = 600, 1000 epochs: split "
         "draw 0 x seeds 123-127, seed 123 x draws 0-4) plus every other (seed, draw) pair of that configuration; cells "
         "not trained yet say `not run`.",
         "* `thresholds.json`, `val_computed.csv` (validation MAC of runs that no d_score table holds, scored here; cache).",
         "* Figures: `results/T26_ablation/figures/fig_torsion_share.*`, `fig_torsion_curves.*`, `fig_torsion_asymmetry.*`.", "",
         "## Identified share (validation, best_model)", "",
         "| model | edge input | N | epochs | loss | node | pool | identified k/n | not identified (seed/draw) |",
         "|---|---|---:|---:|---|---|---|---:|---|"]
    for g in identified_share(rows):
        L.append(f"| {g['model']} | {g['edge']} | {g['N']} | {g['epochs']} | {g['shape_loss']} | {g['node_mode']} | {g['pool']} | "
                 f"{g['k_identified']}/{g['n_runs']} | {g['not_identified'] or '-'} |")
    (out / "README.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"  wrote {(out / 'README.md').relative_to(REPO)}", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
