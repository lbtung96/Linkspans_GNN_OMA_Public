"""T25 - leak-free leave-one-bridge-out fine-tuning on the nine real bridges (archive s7_finetune, own-record networks).

    python tools/run_stage.py pipeline/d_finetune.py --nets t25_main_N2000_s123 ... [--start-ckpt best_model] [--workers 4]
        # the default plan: full x validation offsets 1-8, head_only and frozen_processor at offset 1
    python tools/run_stage.py pipeline/d_finetune.py --nets ... --variants full head_only --val-offsets 1 2   # a custom plan
    python tools/run_stage.py pipeline/d_finetune.py --mock          # 2 folds, 3 epochs, the default plan reduced

Plan.  With neither --variants nor --val-offsets the DEFAULT plan runs (PLAN_DEFAULT): variant `full` at every
validation-bridge offset 1-8 (each fold once per validation bridge: the rotation), `head_only` and `frozen_processor`
at offset 1 only (s7's "next bridge").  Giving --variants and/or --val-offsets runs their cross product instead
(missing one defaults to full / 1).

Protocol (s7, unchanged unless listed): nested leave-one-out over the nine bridges (fr_common.LOOCV); for held-out bridge
t the validation bridge is LOOCV[(i + offset) % 9] (offset 1 = "the next one", the archive), the other seven train, t is
touched once at the end.  Adam, encoder lr 1e-5 / head lr 1e-4, weight decay 1e-4, gradient clip 1.0, cosine annealing over
500 epochs (eta_min 1e-7), patience 50 on the validation bridge's sensor-node MAC (sign-aligned), seed 123 per fold, one
graph per step, dropout on as in training.  Inputs: data/field_inputs_v2 (Phase P order), hybrid graphs, SSI labels at the
sensor nodes, FE targets for the FE-node score; edges by the network's edge mode (802-d: coherency + stored orientation).

Changes from s7 (reviewer comments EC-37 / EC-38):
  * shape term   GraphSAGE_Modal_GNN.signinv_shape_loss(pred[sensor_idx], y_ssi, batch_num_nodes=[n_sensors]) (the pre-training
                 loss) instead of MSE (--shape-loss mse restores s7).  Frequency term: 0.25 x MSE on z-scored frequencies, as s7.
  * start        --start-ckpt best_model | best_shape_model | last_model (the checkpoint fine-tuning begins from)
  * epoch 0      the un-updated network is a candidate for the best epoch (strictly-greater rule: a later epoch must beat it),
                 so fine-tuning may choose "no update"; --no-epoch0 restores s7 (epochs 1..500 only)
  * variants     full            every weight trains (the baseline)
                 head_only       only node_decoder + freq_head train; encoders and message-passing layers are frozen
                 frozen_processor  node / edge encoders and both heads train; the message-passing layers (`layers`) are frozen
                 (frozen modules are also held in eval mode: no dropout)
  * rotated      --val-offsets 1 2 ... 8 runs every fold once per validation-bridge choice (the validation bridge rotates through
    validation   the other bridges), so the dependence on WHICH bridge validates can be read off (rows carry val_offset)
  * paired       every fold also scores the start network (zero-shot) on the held-out bridge: per-bridge paired changes
                 (fine-tuned - zero-shot) of MAC vs SSI (per mode and mean), MAC vs the FE target and the frequency error vs SSI
Scores per fold: MAC vs SSI at the sensor nodes, MAC vs the FE target at every FE node, predicted frequencies; per-node
predictions of the zero-shot and the fine-tuned network (hybrid graph, every node) go to preds/<run>__<variant>__....npz.

Writes results/T25_downstream/finetune/{finetune.csv, paired_changes.csv (per bridge), paired_summary.csv (mean change, bootstrap
over the nine bridges, bridges improved), meta.json, preds/}.
Torch threads: 2 per process.

T27 (2026-12-02): `--results T27` writes to results/T27_downstream_orient/finetune<tag>; --group t27main | t27mask (T27 names);
its default plan runs full at offsets 1-8 and head_only at offset 1 (no frozen_processor).
--mock --results T27: the T27 mock main and mask networks (seed 123 each).

Node input: a network trained with the measured flag (psd_mask, read from its run folder) gets 1 at the hybrid graph's
sensor nodes (the recordings) and 0 at every FE node (propagated) - in training folds and scoring alike.
"""

from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import d_common as D  # noqa: E402

BRIDGES = list(D.C.LOOCV)
ENCODER_LR, HEAD_LR, WEIGHT_DECAY, GRAD_CLIP = 1e-5, 1e-4, 1e-4, 1.0
MAX_EPOCHS, PATIENCE, FREQ_W, ETA_MIN, FOLD_SEED = 500, 50, 0.25, 1e-7, 123
ENCODER_PARTS = ("node_encoder", "edge_encoder", "layers")
TRAINABLE = {"full": None,
             "head_only": ("node_decoder", "freq_head"),
             "frozen_processor": ("node_encoder", "edge_encoder", "node_decoder", "freq_head")}
GRAPH_ROOT = D.REPO / "phase3_real_graphs"
PLAN_DEFAULT = (("full", tuple(range(1, 9))), ("head_only", (1,)), ("frozen_processor", (1,)))
PLAN_MOCK = (("full", (1, 2)), ("head_only", (1,)), ("frozen_processor", (1,)))

_DATA: dict = {}


def load_bridges(edge: str, node_mode: str = "psd") -> dict:
    """The nine bridges' graphs with the network's edge and node input (data/field_inputs_v2, hybrid graphs; psd_mask:
    flag 1 at the sensor nodes, 0 at the FE nodes)."""
    import dgl
    import torch
    import fr_edge_modes
    import s5_zeroshot as S5

    key = ("data", edge, node_mode)
    if key in _DATA:
        return _DATA[key]
    raw = S5.load_structures(D.C.REAL_FEATURES)
    out = {}
    for s, d in raw.items():
        pkg = np.load(GRAPH_ROOT / s / "graph_package.npz", allow_pickle=False)
        if not np.array_equal(pkg["edge_index"].astype(np.int64), d["ei"]):
            raise RuntimeError(f"{s}: graph_package edge_index differs from the field inputs")
        e_in = fr_edge_modes.edge_input(edge, d["ea"], fr_edge_modes.orientation({"edge_attr_geom": pkg["edge_attr_geom"]}))
        g = dgl.graph((d["ei"][0], d["ei"][1]), num_nodes=d["n"])
        g.ndata["x"] = torch.tensor(np.asarray(D.node_input(np.asarray(d["x"], np.float32), node_mode, d["sensor_idx"]), np.float32))
        g.edata["edge_x"] = torch.tensor(e_in, dtype=torch.float32)
        out[s] = {"graph": g, "sensor_idx": d["sensor_idx"], "y_ssi": torch.tensor(d["y_ssi"], dtype=torch.float32),
                  "y_ssi_np": d["y_ssi"], "ssi_freq": d["ssi_freq"], "fe_t": d["fe_t_det"], "fe_freq": d["fe_freq"],
                  "n_fe": d["n_fe"], "y_freq_hz": torch.tensor(d["ssi_freq"], dtype=torch.float32)}
    _DATA[key] = out
    return out


def _sensor_mac(p: np.ndarray, d: dict) -> np.ndarray:
    return np.array([D.mac(p[d["sensor_idx"], m], d["y_ssi_np"][:, m]) for m in range(4)])


def _predict(model, d):
    import torch
    model.eval()
    with torch.no_grad():
        o = model(d["graph"], d["graph"].ndata["x"], d["graph"].edata["edge_x"])
    return o.pred_mode_shape_abs.numpy(), o.pred_freq


def _set_trainable(model, variant: str):
    """Freeze by variant; returns (parameter groups, frozen modules to hold in eval mode)."""
    keep = TRAINABLE[variant]
    enc, head, frozen = [], [], []
    for name, p in model.named_parameters():
        top = name.split(".")[0]
        on = keep is None or top in keep
        p.requires_grad_(on)
        if on:
            (enc if top in ENCODER_PARTS else head).append(p)
    if keep is not None:
        frozen = [m for n, m in model.named_children() if n not in keep]
    return enc, head, frozen


def fold(task: tuple) -> dict:
    (net, run_dir, edge, variant, start_ckpt, held, offset, epoch0, shape_loss, max_epochs, patience) = task
    node_mode = D.node_mode(Path(run_dir), start_ckpt)
    import torch
    import torch.nn.functional as F
    import GraphSAGE_Modal_GNN as gs

    torch.set_num_threads(D.THREADS)
    t0 = time.time()
    data = load_bridges(edge, node_mode)
    model, fstats, _, checkpoint = D.load_net(Path(run_dir), start_ckpt)
    torch.manual_seed(FOLD_SEED)
    np.random.seed(FOLD_SEED)
    i = BRIDGES.index(held)
    val = BRIDGES[(i + offset) % len(BRIDGES)]
    train_s = [s for s in BRIDGES if s not in (held, val)]
    enc, head, frozen = _set_trainable(model, variant)
    opt = torch.optim.Adam([{"params": enc, "lr": ENCODER_LR, "weight_decay": WEIGHT_DECAY},
                            {"params": head, "lr": HEAD_LR, "weight_decay": WEIGHT_DECAY}])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=MAX_EPOCHS, eta_min=ETA_MIN)
    fmean = torch.tensor(fstats.freq_mean_hz, dtype=torch.float32)
    fstd = torch.tensor(fstats.freq_std_hz, dtype=torch.float32)

    def loss_fn(o, d):
        sens = torch.tensor(d["sensor_idx"], dtype=torch.long)
        pred = o.pred_mode_shape_abs[sens, :]
        if shape_loss == "signinv":
            ls = gs.signinv_shape_loss(pred, d["y_ssi"], batch_num_nodes=[int(sens.numel())])
        else:
            ls = F.mse_loss(pred, d["y_ssi"])
        lf = F.mse_loss(o.pred_freq.squeeze(0), (d["y_freq_hz"] - fmean) / fstd)
        return ls + FREQ_W * lf

    # the start network's own predictions (zero-shot) on the held-out and the validation bridge
    zs_p, zs_pf = _predict(model, data[held])
    zs_f = gs.denormalize_frequency_predictions(zs_pf, fstats).numpy().reshape(-1)
    v0 = float(np.mean(_sensor_mac(_predict(model, data[val])[0], data[val])))
    best_mac, best_epoch, best_state, wait = (v0, 0, deepcopy(model.state_dict()), 0) if epoch0 else (-1.0, 0, None, 0)
    epoch = 0
    for epoch in range(1, max_epochs + 1):
        model.train()
        for m in frozen:
            m.eval()
        for s in train_s:
            d = data[s]
            opt.zero_grad()
            o = model(d["graph"], d["graph"].ndata["x"], d["graph"].edata["edge_x"])
            loss_fn(o, d).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            opt.step()
        sched.step()
        vm = float(np.mean(_sensor_mac(_predict(model, data[val])[0], data[val])))
        if vm > best_mac:
            best_mac, best_epoch, wait, best_state = vm, epoch, 0, deepcopy(model.state_dict())
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(best_state)
    d = data[held]
    p, pf = _predict(model, d)
    f = gs.denormalize_frequency_predictions(pf, fstats).numpy().reshape(-1)
    n_fe = d["n_fe"]
    rows = []
    for m, name in enumerate(D.MODES):
        rows.append({"net": net, "group": D.run_group(net), "seed": D.run_seed(net), "edge": edge, "node_mode": node_mode,
                     "variant": variant,
                     "start_ckpt": start_ckpt, "epoch0_eligible": int(epoch0), "shape_loss": shape_loss, "val_offset": offset,
                     "held_out": held, "val_struct": val, "n_train": len(train_s), "mode": name,
                     "mac_vs_ssi": D.mac(p[d["sensor_idx"], m], d["y_ssi_np"][:, m]),
                     "mac_vs_ssi_zeroshot": D.mac(zs_p[d["sensor_idx"], m], d["y_ssi_np"][:, m]),
                     "mac_vs_fe": D.mac(p[:n_fe, m], d["fe_t"][:, m]), "mac_vs_fe_zeroshot": D.mac(zs_p[:n_fe, m], d["fe_t"][:, m]),
                     "pred_freq_hz": float(f[m]), "pred_freq_zeroshot_hz": float(zs_f[m]), "ssi_freq_hz": float(d["ssi_freq"][m]),
                     "fe_freq_hz": float(d["fe_freq"][m]), "best_epoch": best_epoch, "stopped_epoch": epoch,
                     "val_mac_start": v0, "val_mac_best": best_mac, "fold_wall_s": round(time.time() - t0, 1)})
    return {"rows": rows, "ft": p.astype(np.float32), "zs": zs_p.astype(np.float32), "key": (net, variant, start_ckpt, offset, held)}


def paired(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    """Per bridge (mean over the modes, seed-averaged within a group) and the summary over the nine bridges."""
    per, summ = [], []
    cfgs = sorted({(r["group"], r["variant"], r["start_ckpt"], r["val_offset"], r["epoch0_eligible"], r["shape_loss"]) for r in rows})
    for cfg in cfgs:
        g = [r for r in rows if (r["group"], r["variant"], r["start_ckpt"], r["val_offset"], r["epoch0_eligible"], r["shape_loss"]) == cfg]
        seeds = sorted({r["seed"] for r in g}, key=lambda x: (x is None, x))
        rec = []
        for b in BRIDGES:
            gb = [r for r in g if r["held_out"] == b]
            if not gb:
                continue
            d = {"group": cfg[0], "variant": cfg[1], "start_ckpt": cfg[2], "val_offset": cfg[3], "epoch0_eligible": cfg[4],
                 "shape_loss": cfg[5], "held_out": b, "n_seeds": len(seeds),
                 "mac_ssi_zeroshot": float(np.mean([r["mac_vs_ssi_zeroshot"] for r in gb])),
                 "mac_ssi_finetuned": float(np.mean([r["mac_vs_ssi"] for r in gb]))}
            d["d_mac_ssi"] = d["mac_ssi_finetuned"] - d["mac_ssi_zeroshot"]
            for m in D.MODES:
                gm = [r for r in gb if r["mode"] == m]
                d[f"d_mac_ssi_{m}"] = float(np.mean([r["mac_vs_ssi"] - r["mac_vs_ssi_zeroshot"] for r in gm]))
            d["d_mac_fe"] = float(np.mean([r["mac_vs_fe"] - r["mac_vs_fe_zeroshot"] for r in gb]))
            d["d_freq_abs_err_ssi_hz"] = float(np.mean([abs(r["pred_freq_hz"] - r["ssi_freq_hz"]) - abs(r["pred_freq_zeroshot_hz"] - r["ssi_freq_hz"])
                                                       for r in gb]))
            d["best_epoch_mean"] = float(np.mean([r["best_epoch"] for r in gb]))
            d["no_update_share"] = float(np.mean([r["best_epoch"] == 0 for r in gb]))
            per.append(d); rec.append(d)
        s = {k: cfg[j] for j, k in enumerate(("group", "variant", "start_ckpt", "val_offset", "epoch0_eligible", "shape_loss"))}
        s.update({"n_bridges": len(rec), "n_seeds": len(seeds)})
        rng = np.random.default_rng(D.BOOT_SEED)
        for c in ("d_mac_ssi", "d_mac_ssi_B1", "d_mac_ssi_T1", "d_mac_ssi_B2", "d_mac_ssi_T2", "d_mac_fe", "d_freq_abs_err_ssi_hz"):
            v = np.array([r[c] for r in rec])
            idx = rng.integers(0, v.size, size=(D.BOOT_N, v.size))
            bm = v[idx].mean(axis=1)
            s[c], s[f"{c}_lo"], s[f"{c}_hi"] = float(v.mean()), float(np.percentile(bm, 2.5)), float(np.percentile(bm, 97.5))
        s["bridges_improved"] = int(sum(r["d_mac_ssi"] > 0 for r in rec))
        s["mac_ssi_zeroshot"] = float(np.mean([r["mac_ssi_zeroshot"] for r in rec]))
        s["mac_ssi_finetuned"] = float(np.mean([r["mac_ssi_finetuned"] for r in rec]))
        s["no_update_share"] = float(np.mean([r["no_update_share"] for r in rec]))
        s["boot"] = f"unit: bridge (9), {D.BOOT_N} replicates, percentile 95 %, seed {D.BOOT_SEED}; seeds averaged per bridge first"
        summ.append(s)
    return per, summ


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--nets", nargs="+", default=None)
    ap.add_argument("--group", choices=["main", "sweep", "ec04", "mask", "maskflag", "mock", "t27main", "t27sweep", "t27mask", "t27mock", "t28mask", "t28mock"], default=None)
    ap.add_argument("--variants", nargs="+", default=None, choices=list(TRAINABLE),
                    help="custom plan (with --val-offsets): their cross product; default: PLAN_DEFAULT")
    ap.add_argument("--start-ckpt", default="best_model", choices=list(D.CKPTS))
    ap.add_argument("--val-offsets", type=int, nargs="+", default=None)
    ap.add_argument("--no-epoch0", action="store_true")
    ap.add_argument("--shape-loss", choices=["signinv", "mse"], default="signinv")
    ap.add_argument("--bridges", nargs="+", default=None, help="held-out bridges (default all nine; smoke only)")
    ap.add_argument("--epochs", type=int, default=MAX_EPOCHS)
    ap.add_argument("--patience", type=int, default=PATIENCE)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--tag", default="")
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--results", choices=["T25", "T27", "T28"], default="T25",
                    help="T27: write to results/T27_downstream_orient/finetune<tag> (T27 networks)")
    a = ap.parse_args()
    D.set_mock(a.mock)
    if a.results == "T28":
        D.use_t28_results()
        if a.mock and not a.nets:
            a.nets = D.t28_group_names("t28mock")
    if a.results == "T27":                                   # T27 (2026-12-02)
        D.use_t27_results()
        if a.mock and not a.nets:
            import d_score as S
            a.nets = [n for n in S.t27_mock_nets(("t27main", "t27mask")) if n.endswith("_s123")]
    if a.variants is None and a.val_offsets is None:
        plan = (PLAN_MOCK if a.mock else PLAN_DEFAULT)[:2] if a.results in ("T27", "T28") else (PLAN_MOCK if a.mock else PLAN_DEFAULT)
        plan_name = "mock (default reduced)" if a.mock else "default"
    else:
        plan = tuple((v, tuple(a.val_offsets or [1])) for v in (a.variants or ["full"]))
        plan_name = "custom"
    if a.mock:
        a.nets = a.nets or ["ec_t22_K1_cohorient_signinv_N600_s123"]
        a.bridges, a.epochs, a.workers = a.bridges or BRIDGES[:2], 3, min(a.workers, 4)
    if a.nets is None:
        import d_score as S
        a.nets = S.resolve_nets(a)
    a.variants = sorted({v for v, _ in plan}, key=list(TRAINABLE).index)
    a.val_offsets = sorted({o for _, offs in plan for o in offs})
    out = D.out_dir(f"finetune{a.tag}")
    tasks = []
    for n in a.nets:
        rd = D.resolve_run(n)
        edge = D.ckpt_info(rd, a.start_ckpt)["edge"]
        for v, offs in plan:
            for off in offs:
                for b in (a.bridges or BRIDGES):
                    tasks.append((n, str(rd), edge, v, a.start_ckpt, b, off, not a.no_epoch0, a.shape_loss, a.epochs, a.patience))
    t0 = time.time()
    rows, preds = [], {}
    with ProcessPoolExecutor(max_workers=max(1, min(a.workers, len(tasks)))) as ex:
        for res in ex.map(fold, tasks):
            rows += res["rows"]
            net, v, ck, off, held = res["key"]
            preds.setdefault((net, v, ck, off), {}).update({f"{held}|ft": res["ft"], f"{held}|zs": res["zs"]})
            r = res["rows"]
            D.log(f"  {net[-24:]:<24} {v:<16} off {off} {held:<11} SSI MAC zs {np.mean([x['mac_vs_ssi_zeroshot'] for x in r]):.3f} -> "
                  f"ft {np.mean([x['mac_vs_ssi'] for x in r]):.3f}  best ep {r[0]['best_epoch']}/{r[0]['stopped_epoch']} "
                  f"({r[0]['fold_wall_s']:.0f}s)")
            D.write_csv(out / "finetune_partial.csv", rows)
    D.write_csv(out / "finetune.csv", rows)
    (out / "finetune_partial.csv").unlink(missing_ok=True)
    (out / "preds").mkdir(exist_ok=True)
    for (net, v, ck, off), dd in preds.items():
        np.savez_compressed(out / "preds" / f"{net}__{v}__{ck}__v{off}.npz", **dd)
    per, summ = paired(rows)
    D.write_csv(out / "paired_changes.csv", per)
    D.write_csv(out / "paired_summary.csv", summ)
    D.write_json(out / "meta.json", {
        "nets": a.nets, "plan": plan_name, "plan_detail": {v: list(o) for v, o in plan}, "variants": a.variants,
        "start_ckpt": a.start_ckpt, "val_offsets": a.val_offsets, "epoch0_eligible": not a.no_epoch0,
        "node_modes": {n: D.node_mode(D.resolve_run(n), a.start_ckpt) for n in a.nets},
        "shape_loss": a.shape_loss, "max_epochs": a.epochs, "patience": a.patience, "fold_seed": FOLD_SEED,
        "inputs": "data/field_inputs_v2", "lr": {"encoder": ENCODER_LR, "head": HEAD_LR}, "threads": D.THREADS, "mock": a.mock,
        "trainable": {k: (v if v else "all") for k, v in TRAINABLE.items()}, "wall_s": round(time.time() - t0, 1)})
    for s in summ:
        D.log(f"{s['group']:<36} {s['variant']:<16} off {s['val_offset']}  MAC vs SSI {s['mac_ssi_zeroshot']:.3f} -> "
              f"{s['mac_ssi_finetuned']:.3f}  (d {s['d_mac_ssi']:+.3f} [{s['d_mac_ssi_lo']:+.3f}, {s['d_mac_ssi_hi']:+.3f}], "
              f"{s['bridges_improved']}/{s['n_bridges']} improved, no update {s['no_update_share']:.2f})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
