"""T27 paper analyses from stored predictions, FE targets and curated SSI files.

Run: python tools/run_stage.py pipeline/t27_extra_metrics.py --part all
No network is loaded by this stage.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import scipy.io

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import d_common as D

ROOT = D.REPO / "results/T27_downstream_orient"
OUT = ROOT / "extra"
SETS = ("T26_sealed_in", "T24_unseen_in", "T24_unseen_out")
MODES = D.MODES
NETS = tuple(f"t27_main_N2000_s{s}" for s in (123, 124, 125))


def write(name, rows):
    if not rows:
        raise ValueError(f"empty table: {name}")
    D.write_csv(OUT / name, rows)
    print(f"[table] {name}: {len(rows)} rows", flush=True)


def signed_rmse(p, y):
    pn = p / (np.max(np.abs(p)) + 1e-30)
    return float(np.sqrt(np.mean(((1 if pn @ y >= 0 else -1) * pn - y) ** 2)))


def synthetic():
    per, shape, cross, strata, gap_rows = [], [], [], [], []
    worst = 0.0
    for set_name in SETS:
        score = ROOT / "score" / set_name
        ref = {(r["run"], r["sample"]): r for r in D.read_csv(score / "per_sample.csv.gz")
               if r["ckpt"] == "best_model" and r["run"] in NETS}
        files = {f.name: f for f in D.test_files(set_name, label_set="v2")}
        for net in NETS:
            d = np.load(score / "preds" / f"{net}__best_model.npz")
            names = [str(n) for n in d["names"]]
            counts = d["node_counts"]
            starts = np.r_[0, np.cumsum(counts)]
            for k, name in enumerate(names):
                p = d["pred"][starts[k]:starts[k + 1]].astype(float)
                y = d["target"][starts[k]:starts[k + 1]].astype(float)
                x = np.array([[D.mac(p[:, i], y[:, j]) for j in range(4)] for i in range(4)])
                rr = ref[(net, name)]
                ng = int(rr["Ng"])
                ft = d["freq_true"][k].astype(float)
                fp = d["freq_pred"][k].astype(float)
                # The saved sample is inspected for an all-mode frequency vector.
                with np.load(files[name]) as sample:
                    all_freq = next((np.asarray(sample[q], float).reshape(-1) for q in
                                     ("freq_all_hz", "all_freq_hz", "modal_frequencies_hz") if q in sample), None)
                source = "freq_all_hz" if all_freq is not None else "four_targets"
                freqs = all_freq if all_freq is not None else ft
                for i, mode in enumerate(MODES):
                    worst = max(worst, abs(x[i, i] - float(rr[f"mac_{mode}"])))
                    others = np.delete(freqs, np.argmin(abs(freqs - ft[i])))
                    gap = float(np.min(abs(others - ft[i])) / ft[i])
                    gap_bin = "<5%" if gap < .05 else "5-10%" if gap < .10 else "10-20%" if gap < .20 else ">=20%"
                    q = dict(set=set_name, run=net, seed=D.run_seed(net), sample=name, Ng=ng, mode=mode,
                             mac=x[i, i], rmse_signed=signed_rmse(p[:, i], y[:, i]),
                             swapped=int(np.max(np.delete(x[i], i)) > x[i, i]),
                             freq_abs_err_hz=abs(fp[i] - ft[i]), freq_relative_err=abs(fp[i] - ft[i]) / ft[i],
                             gap_relative=gap, gap_bin=gap_bin, gap_source=source)
                    per.append(q)
                    for j, target in enumerate(MODES):
                        cross.append(dict(set=set_name, run=net, sample=name, Ng=ng, pred_slot=mode,
                                          target_mode=target, cross_mac=x[i, j]))
            print(f"[synthetic] {set_name} {net}: {len(names)} structures", flush=True)
    if worst > 1e-6:
        raise AssertionError(f"MAC gate failed: {worst}")
    print(f"[gate] per-structure MAC max difference {worst:.3g} <= 1e-6 PASS")
    for set_name in SETS:
        for mode in MODES:
            for run in (*NETS, "seed_mean"):
                a = [r for r in per if r["set"] == set_name and r["mode"] == mode and
                     (r["run"] == run if run != "seed_mean" else r["run"] == NETS[0])]
                if run == "seed_mean":
                    by = {(r["sample"], r["mode"]): [] for r in a}
                    for r in per:
                        if r["set"] == set_name and r["mode"] == mode:
                            by[(r["sample"], r["mode"])].append(r)
                    a = [{**v[0], **{c: float(np.mean([z[c] for z in v])) for c in
                                        ("mac", "rmse_signed", "swapped")},
                          "success_0_8": float(np.mean([z["mac"] >= .8 for z in v])),
                          "success_0_9": float(np.mean([z["mac"] >= .9 for z in v]))} for v in by.values()]
                ng = [r["Ng"] for r in a]
                row = dict(set=set_name, run=run, mode=mode, n_structures=len(a))
                for col, value in (("mac", np.array([r["mac"] for r in a])),
                                   ("rmse_signed", np.array([r["rmse_signed"] for r in a])),
                                   ("swap_rate", np.array([r["swapped"] for r in a])),
                                   ("mac_ge_0_8", np.array([r.get("success_0_8", float(r["mac"] >= .8)) for r in a])),
                                   ("mac_ge_0_9", np.array([r.get("success_0_9", float(r["mac"] >= .9)) for r in a]))):
                    row[col + "_mean"] = float(value.mean())
                    if col in ("mac", "rmse_signed"):
                        row[col + "_median"] = float(np.median(value))
                    row[col + "_lo"], row[col + "_hi"] = D.strat_boot(value, ng)
                shape.append(row)
        for run in (*NETS, "seed_mean"):
            for pred in MODES:
                for target in MODES:
                    a = [r for r in cross if r["set"] == set_name and r["pred_slot"] == pred and
                         r["target_mode"] == target]
                    if run != "seed_mean":
                        a = [r for r in a if r["run"] == run]
                    else:
                        a = [dict(Ng=z[0]["Ng"], cross_mac=np.mean([q["cross_mac"] for q in z]))
                             for z in ([r for r in a if r["sample"] == s] for s in sorted({r["sample"] for r in a}))]
                    v = [r["cross_mac"] for r in a]
                    lo, hi = D.strat_boot(v, [r["Ng"] for r in a])
                    strata.append(dict(set=set_name, run=run, pred_slot=pred, target_mode=target,
                                       mean_cross_mac=float(np.mean(v)), lo=lo, hi=hi))
        for ng in (2, 3, 4, 5):
            all_r = [r for r in per if r["set"] == set_name and r["Ng"] == ng]
            any_bad = {(net, s): min(r["mac"] for r in all_r if r["sample"] == s and r["run"] == net)
                       for net in NETS for s in {r["sample"] for r in all_r}}
            for mode in MODES:
                a = [r for r in all_r if r["mode"] == mode]
                m = np.array([r["mac"] for r in a])
                e = np.array([r["freq_abs_err_hz"] for r in a])
                gap_rows.append(dict(set=set_name, Ng=ng, mode=mode, n_mode_slots=len(a),
                                     mac_mean=m.mean(), mac_p05=np.percentile(m, 5), mac_p10=np.percentile(m, 10),
                                     share_mode_slots_mac_lt_0_5=np.mean(m < .5),
                                     n_structure_seed_pairs=len(any_bad),
                                     share_structure_seed_pairs_any_mac_lt_0_5=np.mean(np.array(list(any_bad.values())) < .5),
                                     freq_abs_mean_hz=e.mean(), freq_abs_median_hz=np.median(e),
                                     freq_abs_p95_hz=np.percentile(e, 95),
                                     freq_relative_mean=np.mean([r["freq_relative_err"] for r in a])))
    bins = []
    for set_name in SETS:
        for mode in MODES:
            for label in ("<5%", "5-10%", "10-20%", ">=20%"):
                a = [r for r in per if r["set"] == set_name and r["mode"] == mode and r["gap_bin"] == label]
                bins.append(dict(set=set_name, mode=mode, gap_bin=label, n_mode_slots=len(a),
                                 n_structures=len({r["sample"] for r in a}), gap_source=";".join(sorted({r["gap_source"] for r in a})),
                                 mac_mean=float(np.mean([r["mac"] for r in a])) if a else "",
                                 freq_mae_hz=float(np.mean([r["freq_abs_err_hz"] for r in a])) if a else ""))
    write("shape_per_sample.csv.gz", per)
    write("shape_summary.csv", shape)
    write("cross_mac.csv", strata)
    write("error_strata.csv", gap_rows)
    write("modal_gap_strata.csv", bins)
    return worst


def calibration():
    source = D.read_csv(ROOT / "finetune/finetune.csv")
    rows = []
    lookup = {(r["net"], int(r["val_offset"]), r["held_out"], r["mode"], r["variant"]): r for r in source}
    for r in source:
        if r["variant"] != "full" or r["net"] not in NETS:
            continue
        key = (r["net"], int(r["val_offset"]), r["held_out"], r["mode"])
        train = [z for z in source if z["net"] == r["net"] and z["val_offset"] == r["val_offset"] and
                 z["mode"] == r["mode"] and z["variant"] == "full" and
                 z["held_out"] not in (r["held_out"], r["val_struct"])]
        if len(train) != 7:
            raise AssertionError(f"calibration fold has {len(train)} training bridges: {key}")
        delta = np.mean([float(z["ssi_freq_hz"]) - float(z["pred_freq_zeroshot_hz"]) for z in train])
        ratio = np.mean([float(z["ssi_freq_hz"]) / float(z["pred_freq_zeroshot_hz"]) for z in train])
        truth = float(r["ssi_freq_hz"])
        zs = float(r["pred_freq_zeroshot_hz"])
        for arm, pred in (("zero_shot", zs), ("offset", zs + delta), ("ratio", zs * ratio)):
            rows.append(dict(net=r["net"], seed=r["seed"], held_out=r["held_out"], val_offset=r["val_offset"],
                             mode=r["mode"], arm=arm, pred_hz=pred, ssi_hz=truth,
                             abs_err_hz=abs(pred - truth), abs_err_percent=100 * abs(pred - truth) / truth,
                             delta_hz=delta, ratio=ratio))
        for arm in ("full", "head_only", "mask"):
            match = lookup.get((*key, arm))
            if match is None:
                continue
            pred = float(match["pred_freq_hz"])
            rows.append(dict(net=r["net"], seed=r["seed"], held_out=r["held_out"], val_offset=r["val_offset"],
                             mode=r["mode"], arm=arm, pred_hz=pred, ssi_hz=truth,
                             abs_err_hz=abs(pred - truth), abs_err_percent=100 * abs(pred - truth) / truth))
    for r in source:
        if r["group"] != "t27_mask_N2000":
            continue
        truth = float(r["ssi_freq_hz"])
        pred = float(r["pred_freq_hz"])
        rows.append(dict(net=r["net"], seed=r["seed"], held_out=r["held_out"], val_offset=r["val_offset"],
                         mode=r["mode"], arm="mask_" + r["variant"], pred_hz=pred, ssi_hz=truth,
                         abs_err_hz=abs(pred - truth), abs_err_percent=100 * abs(pred - truth) / truth))
    summary = []
    for arm in sorted({r["arm"] for r in rows}):
        a = [r for r in rows if r["arm"] == arm]
        summary.append(dict(arm=arm, n_mode_folds=len(a), mae_hz=np.mean([r["abs_err_hz"] for r in a]),
                            mape_percent=np.mean([r["abs_err_percent"] for r in a])))
    paired = [r for r in D.read_csv(ROOT / "finetune/paired_changes.csv")
              if r["group"] in ("t27_main_N2000", "t27_mask_N2000") and r["variant"] in ("full", "head_only")]
    diffs = []
    for ref in paired:
        a = [r for r in source if r["group"] == ref["group"] and r["variant"] == ref["variant"]
             and r["held_out"] == ref["held_out"] and r["val_offset"] == ref["val_offset"]]
        delta = np.mean([abs(float(r["pred_freq_hz"]) - float(r["ssi_freq_hz"])) -
                         abs(float(r["pred_freq_zeroshot_hz"]) - float(r["ssi_freq_hz"])) for r in a])
        diffs.append(abs(delta - float(ref["d_freq_abs_err_ssi_hz"])))
    gate = max(diffs)
    if gate > 1e-9:
        raise AssertionError(f"fine-tuning frequency-error gate failed: {gate}")
    write("calibration_folds.csv", rows)
    write("calibration_summary.csv", summary)
    bridge = []
    for arm in sorted({r["arm"] for r in rows}):
        for held in D.C.LOOCV:
            a = [r for r in rows if r["arm"] == arm and r["held_out"] == held]
            bridge.append(dict(bridge=held, arm=arm, n_mode_folds=len(a),
                               mae_hz=np.mean([r["abs_err_hz"] for r in a]),
                               mape_percent=np.mean([r["abs_err_percent"] for r in a])))
    write("calibration_bridge.csv", bridge)
    print(f"[gate] frequency-error change vs paired_changes.csv max difference {gate:.3g} <= 1e-9 PASS")
    return gate


def field():
    selection = json.loads((D.REPO / "SSI_modal_infor/mode_selection.json").read_text(encoding="utf-8"))
    src = Path(selection["source_dir"])
    ssi, fe_rows = [], []
    import s5_zeroshot as S5
    structures = S5.load_structures(D.C.REAL_FEATURES)
    for bridge in D.C.LOOCV:
        cfg = selection["structures"][bridge]
        mat = scipy.io.loadmat(src.parent / cfg["source_stem"] / f"{cfg['source_stem']}_modal_info.mat")
        phi = np.asarray(mat["phi_sel"])
        picked = scipy.io.loadmat(src / f"{cfg['source_stem']}_Data_picked.mat")
        freq = np.asarray(picked["Extracted_frequencies"], float)
        d = structures[bridge]
        for i, mode in enumerate(MODES):
            col = cfg["mode_index"][i] - 1
            z = phi[:, col].reshape(-1)
            picked_shape = np.asarray(picked["phi_sorted"][:, col], float).reshape(-1)
            shape_diff = np.max(np.abs(np.abs(z) / np.max(np.abs(z)) - np.abs(picked_shape)))
            if shape_diff > 1e-10:
                raise AssertionError(f"{bridge} {mode}: complex source column does not match curated real column ({shape_diff})")
            def mpc(v):
                x, y = v.real, v.imag
                xx, yy, xy = x @ x, y @ y, x @ y
                return float(((xx - yy) ** 2 + 4 * xy ** 2) / (xx + yy) ** 2)
            ssi.append(dict(bridge=bridge, mode=mode, source_column_1based=col + 1,
                            ssi_freq_hz=freq[col, 1], mpc_vertical=mpc(z[2::3]), mpc_all=mpc(z)))
            # The decomposition's FE target at the sensor coordinates is available on its hybrid graph.
            idx = np.asarray(d["sensor_idx"], int)
            fe = np.asarray(d["fe_t_det"], float)
            y = np.asarray(d["y_ssi"], float)
            pkg = np.load(D.REPO / "phase3_real_graphs" / bridge / "graph_package.npz")
            fe_sensor = fe[pkg["nearest_fe_node_idx"].astype(int), i]
            fe_rows.append(dict(bridge=bridge, mode=mode, mac_fe_ssi=D.mac(fe_sensor, y[:, i]),
                                fe_freq_hz=d["fe_freq"][i], ssi_freq_hz=d["ssi_freq"][i],
                                abs_freq_diff_hz=abs(d["fe_freq"][i] - d["ssi_freq"][i])))
    write("ssi_mpc.csv", ssi)
    write("fe_ssi_sensor.csv", fe_rows)
    bridge_means = np.array([np.mean([r["mac_fe_ssi"] for r in fe_rows if r["bridge"] == b]) for b in D.C.LOOCV])
    rng = np.random.default_rng(D.BOOT_SEED)
    boot = bridge_means[rng.integers(0, len(bridge_means), (D.BOOT_N, len(bridge_means)))].mean(axis=1)
    fe_summary = [dict(mode="all", n_bridges=len(bridge_means), mean_mac=bridge_means.mean(),
                       ci95_lo=np.percentile(boot, 2.5), ci95_hi=np.percentile(boot, 97.5),
                       mean_abs_freq_diff_hz=np.mean([r["abs_freq_diff_hz"] for r in fe_rows]))]
    for mode in MODES:
        a = [r for r in fe_rows if r["mode"] == mode]
        v = np.array([r["mac_fe_ssi"] for r in a])
        b = v[rng.integers(0, len(v), (D.BOOT_N, len(v)))].mean(axis=1)
        fe_summary.append(dict(mode=mode, n_bridges=len(v), mean_mac=v.mean(),
                               ci95_lo=np.percentile(b, 2.5), ci95_hi=np.percentile(b, 97.5),
                               mean_abs_freq_diff_hz=np.mean([r["abs_freq_diff_hz"] for r in a])))
    write("fe_ssi_summary.csv", fe_summary)


def geometry():
    import build_phase3_graphs as G
    ranges = {2: (4, 4.5), 3: (2.25, 3), 4: (2, 3), 5: (2, 3)}
    rows = []
    for bridge in D.C.LOOCV:
        p = G.STRUCTURES[bridge]
        ng = int(p["Ng"])
        span = float(p["L_mm"]) / 1000
        spacing = float(p["dy_mm"]) / 1000
        width = (ng - 1) * spacing
        for parameter, value, lo, hi in (("span_m", span, 14, 22),
                                         ("girder_spacing_m", spacing, *ranges[ng]),
                                         ("deck_width_m", width, (ng - 1) * ranges[ng][0], (ng - 1) * ranges[ng][1])):
            rows.append(dict(bridge=bridge, Ng=ng, parameter=parameter, value=value, population_min=lo,
                             population_max=hi, inside=int(lo <= value <= hi),
                             signed_margin_to_nearest_bound=min(value - lo, hi - value)))
    write("field_geometry_ranges.csv", rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--part", choices=("all", "synthetic", "calibration", "field", "geometry"), default="all")
    a = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.part in ("all", "synthetic"):
        synthetic()
    if a.part in ("all", "calibration"):
        calibration()
    if a.part in ("all", "field"):
        field()
    if a.part in ("all", "geometry"):
        geometry()
    for path in OUT.glob("*.csv.gz"):
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        (OUT / "LOCAL_TABLES.tsv").write_text("file\tbytes\tsha256\n" + f"{path.name}\t{path.stat().st_size}\t{digest}\n", encoding="utf-8")


if __name__ == "__main__":
    main()
