"""T25 - simulated -> measured: where does the real-bridge gap of a network come from?  (T19 / s6, any network list.)

    python tools/run_stage.py pipeline/d_decomp.py --nets t25_main_N2000_s123 t25_main_N2000_s124 ... [--workers 4]
    python tools/run_stage.py pipeline/d_decomp.py --gate        # a T17 network through this path == T19's rows (1e-5)
    python tools/run_stage.py pipeline/d_decomp.py --mock        # 2 bridges, 2 stand-in networks
    python tools/run_stage.py pipeline/d_decomp.py --nets ... --ckpt best_shape_model --tag _shape   # -> results/T25_downstream/decomp_shape/

T19's analysis (pipeline/u_decomposition.py), whose simulations are reused: data/T19/sims/<bridge>__r{0,1,2}.npz, the
bridges' FE twins under three own records each (SeedSequence([20261150, bridge, k]), 60 s) with the response read at every
FE node, at the sensor nodes only (propagated), and the recordings themselves (field inputs: data/field_inputs_v2).  The only
change to u_decomposition is additive: infer_job(net, spec) takes the network from a spec instead of the T17 registry, so any
list of networks can be run; T19's own main() is unchanged and still reproduces (gates there).

The three comparisons of the paper (mean over the three records first, per bridge and mode):
  (a) ceiling          simulated response at every FE node           vs the FE target   mac_vs_fe_all_fe_nodes
  (b) prop_hybrid      simulated response at the sensors + propagation, hybrid graph      vs the FE target   (same column)
  (c) zeroshot_hybrid  the recordings + propagation (the zero-shot result)                vs SSI at the sensor nodes
                       mac_vs_ssi_sensor_nodes
(a) -> (b) is what measuring only at the sensors costs, (b) -> (c) what real recordings cost beyond that.  The other T19 cases
(prop_fegraph, zeroshot_fegraph) and both frames for every case stay in decomposition.csv.gz.

Node input of a psd_mask network (the maskflag arm; the mode is read from the run folder), flag = 1 where the case
measures, 0 where it propagates (u_decomposition.infer_job, spec["node_mode"]):
  ceiling                         every FE node simulated and read: all 1
  prop_hybrid, zeroshot_hybrid    the hybrid graph's sensor nodes 1, every FE node (propagated) 0
  prop_fegraph, zeroshot_fegraph  the FE subgraph has no sensor node; the FE nodes nearest the sensors
                                  (nearest_fe_node_idx) are flagged 1 as the measurement locations, the rest 0
GraphSAGE networks (the arch jobs, `--group arch`) are loaded through GraphSAGE_Modal_GNN (spec["arch"], u_decomposition.infer_job); the
inputs, frames and tables are the same.
Edge inputs by the network's edge mode (u_decomposition.edges -> fr_edge_modes.edge_input).  Threads: 2 (README, Running notes; the
T17 networks' T19 rows were made at torch's default count, so --gate tolerates the 2e-7 last-bit difference).

Writes results/T25_downstream/decomp/{decomposition.csv.gz, summary.csv (per net x frame), panels.csv (a/b/c per net, bridge,
mode), summary_groups.csv (mean and seed SD per group), gates.json, meta.json, preds/<net>.npz}.
T27 (2026-12-02): `--results T27` writes to results/T27_downstream_orient/decomp<tag>; --group t27main | t27mask | ... (T27 names);
--mock --results T27: the T27 mock main and mask networks.
"""

from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import d_common as D  # noqa: E402

PANELS = (("a", "ceiling", "mac_vs_fe_all_fe_nodes", "Simulated, every FE node, vs FE target"),
          ("b", "prop_hybrid", "mac_vs_fe_all_fe_nodes", "Simulated, sensors + propagation, vs FE target"),
          ("c", "zeroshot_hybrid", "mac_vs_ssi_sensor_nodes", "Measured, sensors + propagation, vs SSI"))
FRAMES = (("FE target, all FE nodes", "mac_vs_fe_all_fe_nodes"), ("SSI, sensor nodes", "mac_vs_ssi_sensor_nodes"))


def spec_of(net: str, ckpt: str, bridges, pred_dir: Path | None) -> dict:
    rd = D.resolve_run(net)
    info = D.ckpt_info(rd, ckpt)
    return {"run_dir": str(rd), "edge": info["edge"], "arm": D.run_group(net), "seed": D.run_seed(net), "ckpt": ckpt,
            "bridges": list(bridges) if bridges else None, "pred_dir": str(pred_dir) if pred_dir else None,
            "node_mode": D.node_mode(rd, ckpt), "arch": info["arch"]}


def _job(args):
    import u_decomposition as U
    net, spec = args
    return U.infer_job(net, spec)


def summarise(rows: list[dict]) -> tuple[list[dict], list[dict], list[dict]]:
    variants = ["ceiling", "prop_fegraph", "prop_hybrid", "zeroshot_hybrid", "zeroshot_fegraph"]
    summ, panels = [], []
    for net in sorted({r["net"] for r in rows}):
        rn = [r for r in rows if r["net"] == net]
        for frame, col in FRAMES:
            out = {"net": net, "arm": rn[0]["arm"], "seed": rn[0]["seed"], "edge_mode": rn[0]["edge_mode"], "frame": frame}
            for v in variants:
                vv = [r for r in rn if r["variant"] == v]
                if not vv:
                    continue
                out[v] = float(np.mean([r[col] for r in vv]))
                for m in D.MODES:
                    out[f"{v}_{m}"] = float(np.mean([r[col] for r in vv if r["mode"] == m]))
            if "ceiling" in out and "zeroshot_hybrid" in out and out["ceiling"] != out["zeroshot_hybrid"]:
                gap = out["ceiling"] - out["zeroshot_hybrid"]
                out["share_sensors[prop_hybrid]"] = (out["ceiling"] - out["prop_hybrid"]) / gap
            out["freq_mae_vs_ssi_zeroshot_hybrid"] = float(np.mean([abs(r["pred_freq_hz"] - r["ssi_freq_hz"])
                                                                   for r in rn if r["variant"] == "zeroshot_hybrid"]))
            out["freq_mae_vs_fe_ceiling"] = float(np.mean([abs(r["pred_freq_hz"] - r["fe_target_freq_hz"])
                                                          for r in rn if r["variant"] == "ceiling"]))
            summ.append(out)
        # the paper's three panels: per bridge and mode, mean over the three records
        for tag, v, col, label in PANELS:
            vv = [r for r in rn if r["variant"] == v]
            for s in sorted({r["structure"] for r in vv}):
                for m in D.MODES:
                    sel = [r for r in vv if r["structure"] == s and r["mode"] == m]
                    ref = "ssi_freq_hz" if col.endswith("sensor_nodes") else "fe_target_freq_hz"
                    panels.append({"net": net, "arm": rn[0]["arm"], "seed": rn[0]["seed"], "panel": tag, "variant": v,
                                   "frame": "SSI" if col.endswith("sensor_nodes") else "FE", "structure": s, "mode": m,
                                   "n_records": len(sel), "mac": float(np.mean([r[col] for r in sel])),
                                   "pred_freq_hz": float(np.mean([r["pred_freq_hz"] for r in sel])),
                                   "ref_freq_hz": float(sel[0][ref])})
    groups = []
    for arm in sorted({s["arm"] for s in summ}):
        for frame, _ in FRAMES:
            ss = [s for s in summ if s["arm"] == arm and s["frame"] == frame]
            out = {"arm": arm, "frame": frame, "n_seeds": len(ss)}
            for k in [k for k in ss[0] if k not in ("net", "arm", "seed", "frame", "edge_mode")]:
                v = np.array([s[k] for s in ss if k in s], dtype=float)
                out[k], out[f"{k}_sd"] = float(v.mean()), D.sd(v)
            groups.append(out)
    return summ, panels, groups


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--nets", nargs="+", default=None)
    ap.add_argument("--group", choices=["main", "sweep", "ec04", "mask", "maskflag", "mock", "arch", "t27main", "t27sweep", "t27mask", "t27mock", "t28mask", "t28mock"], default=None)
    ap.add_argument("--ckpt", default="best_model")
    ap.add_argument("--bridges", nargs="+", default=None)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--tag", default="", help="suffix of the output folder (decomp<tag>), so several checkpoints / network lists can be kept")
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--results", choices=["T25", "T26", "T27", "T28"], default="T25",
                    help="T26: write to results/T26_ablation/decomp<tag> (T26 networks); T27: results/T27_downstream_orient/decomp<tag>")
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
            a.nets = S.t27_mock_nets(("t27main", "t27mask"))
    out = (D.t26_out_dir if a.results == "T26" else D.out_dir)(f"decomp{a.tag}")
    t0 = time.time()
    if a.mock:
        a.nets = a.nets or ["ec_t22_K1_cohorient_signinv_N600_s123", "ec_t22_K1_orient_signinv_N600_s123"]
        a.bridges = a.bridges or list(D.C.LOOCV[:2])
        a.workers = min(a.workers, 2)
    if a.nets is None:
        import d_score as S
        a.nets = S.resolve_nets(a)
    import u_decomposition as U
    miss = [f"{s}__{r}" for s in (a.bridges or D.C.LOOCV) for r in U.OWN if not (U.T19_DATA / f"{s}__{r}.npz").exists()]
    if miss:
        raise SystemExit(f"missing T19 simulations {miss[:3]} ...: run pipeline/u_decomposition.py's sim_job for them first")
    specs = [(n, spec_of(n, a.ckpt, a.bridges, out / "preds")) for n in a.nets]
    rows = []
    with ProcessPoolExecutor(max_workers=max(1, min(a.workers, len(specs)))) as ex:
        for rr in ex.map(_job, specs):
            rows += rr
            D.log(f"[decomp] {rr[0]['net']:<42} ({time.time() - t0:.0f} s)")
    D.write_csv(out / "decomposition.csv.gz", rows)
    summ, panels, groups = summarise(rows)
    D.write_csv(out / "summary.csv", summ)
    D.write_csv(out / "panels.csv", panels)
    D.write_csv(out / "summary_groups.csv", groups)
    gates = {"orientation": U.orient_gate()}
    gates["pass"] = bool(gates["orientation"]["pass"])
    D.write_json(out / "gates.json", gates)
    D.write_json(out / "meta.json", {"nets": a.nets, "ckpt": a.ckpt, "bridges": a.bridges or list(D.C.LOOCV),
                                     "sims": "data/T19/sims (T19, reused)", "records": list(U.OWN), "threads": 2,
                                     "node_modes": {n: s["node_mode"] for n, s in specs},
                                     "psd_mask_flag": "ceiling all 1; *_hybrid sensor nodes 1; *_fegraph nearest-FE nodes 1",
                                     "panels": {t: f"{v} vs {c}" for t, v, c, _ in PANELS}, "mock": a.mock,
                                     "wall_s": round(time.time() - t0, 1)})
    for s in summ:
        D.log(f"{s['net']:<42} {s['frame']:<24} " + " ".join(f"{v} {s[v]:.3f}" for v in ("ceiling", "prop_hybrid", "zeroshot_hybrid")
                                                              if v in s))
    D.log(f"wrote {out} ({time.time() - t0:.0f} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
