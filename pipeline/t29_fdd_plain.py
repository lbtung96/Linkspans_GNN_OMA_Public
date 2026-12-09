"""T29 plain rank-labelled FDD, MAC scored on the measured deck nodes.

Run through tools/run_stage.py. --mock writes a small test run to _mock/.
"""
from __future__ import annotations

import os
for _key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_key, "1")

import argparse
import hashlib
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import mode_identification as F
import sensor_propagation as SP
import t27_ec_common as ECC
import t27_ec_score as ECS
import d_common as D
import d_robust as R
import label_sets as LS
import z_common as Z

ROOT = F.C.REPO
T27 = ROOT / "results/T27_downstream_orient"
MODES = ("B1", "T1", "B2", "T2")
EC17 = ("baseline", "m30", "mN100")
EC36 = ("baseline", "kz050", "kz067", "kz080", "kz125", "kz150", "kz200", "kx050", "kx200")
TOL = 1e-5


def worker_init():
    """No fitted prior is needed for rank-labelled FDD."""
    return None


def evaluate(a3, coords, support, payload, params, freq_all, theta):
    ng, length, dy = int(params["Ng"]), float(params["L_mm"]), float(params["dy_mm"])
    y = np.asarray(payload["y_mode_shape_signed"], float)
    true_f = np.asarray(payload["y_freq_hz"], float).reshape(-1)
    matched = np.asarray(payload["matched_mode_indices"], int)
    deck = ~np.asarray(support, bool)
    s = np.where(deck)[0]
    axis = np.fft.rfftfreq(F.WELCH_NFFT, 1 / float(F.SIM.FS))
    nb = int(np.searchsorted(axis, F.F_MAX_HZ, side="right"))
    f = axis[:nb]
    X = F.segment_spectra(np.asarray(a3, float)[s], float(F.SIM.FS))[:, :, :nb]
    G = np.einsum("igf,jgf->ijf", np.conj(X), X) / X.shape[1]
    cls = F.classes(y, true_f, coords, 0., (ng - 1) * dy, F.X_TOL_FRAC * length)

    def score(m, c, b):
        gb = G[:, :, b]
        ref = int(np.argmax(np.real(np.diag(gb))))
        dk = gb[ref, :] / np.sqrt(gb[ref, ref].real)
        return float(F.mac_c(dk, y[deck, m]))

    given_bins = [int(np.argmin(abs(f - fm))) for fm in true_f]
    common = []
    for m in range(4):
        fh = float(true_f[m])
        common.append(("given", np.nan, m, fh, score(m, cls[m], given_bins[m]), True))
    for th in theta:
        pk = F.peaks(G, f, th)
        chars = [F.character(p["u"], coords[s], 0., (ng - 1) * dy,
                                F.X_TOL_FRAC * length) for p in pk]
        assignment = F.assign_rank(pk, chars)
        for m in range(4):
            i = assignment.get(cls[m])
            common.append(("rank", th, m, float(pk[i]["f"]) if i is not None else np.nan,
                           score(m, cls[m], pk[i]["bin"]) if i is not None else 0., i is not None))
    out = []
    for method, th, m, fh, mac, labelled in common:
        nearest = int(np.argmin(abs(freq_all - fh))) if labelled else -1
        correct = bool(labelled and nearest == matched[m])
        out.append(dict(method=method, theta=th, mode=MODES[m], f_true=float(true_f[m]),
                        f_hat=fh, mac=mac, labelled=bool(labelled), correct=correct,
                        cause="correct" if correct else "wrong_mode" if labelled else "empty",
                        freq_abs_err_hz=abs(fh - true_f[m]) if labelled else np.nan))
    return out


def one(task):
    kind, ts, level, path, labels, theta = task
    t0 = time.perf_counter()
    if kind == "ec":
        raw = ECC.load(path)
        params = ECC.params(raw)
        n = 15 if level == "baseline" or ts == "ec36" else int(raw["t27_ec17_n_modes"])
        sr = ECC.solve(params, n)
        idx = ECC.index(path)
        if ts in ("out", "sealed"):
            # The T24 outside-range / T26 sealed generators used these exact seeds and the 15-mode response.
            # The sealed set (author's decision 2026-12-07): FDD only, settings fixed on validation first; no network
            # is loaded, the network side is read from the stored T27 scores.
            old_base = ECC.BASE
            ECC.BASE = Z.T24_OUT_REC_BASE if ts == "out" else Z.T26_REC_BASE
            try:
                feat, _, a3 = ECC.excitation_features(sr, np.asarray(raw["matched_mode_indices"], int), idx)
            finally:
                ECC.BASE = old_base
        else:
            feat, _, a3 = ECC.excitation_features(sr, np.asarray(raw["matched_mode_indices"], int), idx)
        diff = float(np.max(abs(feat["x_psd"] - raw["x_psd"])))
        gp = ECC.build_projected_graph_from_model(sr.model, include_sensor_map=False)
        gids = np.asarray(gp["graph_node_ids"], int)
        support = {int(v) for v in ECC.sim._resolve_support_nodes(sr.model)}
        sup = np.array([int(v) in support for v in gids])
        target = LS.override_payload(raw, labels) if ts in ("out", "sealed") else raw
        rows = evaluate(a3, np.asarray(raw["coords_xy_mm"], float), sup, target, params,
                        np.asarray(sr.freq_all_hz, float), theta)
        sample = path.name
    else:
        sample = path
        pop = F.C.POP_BROADBAND / sample
        with np.load(pop, allow_pickle=True) as d:
            params = F._parse_params_json(d)
            raw = {k: d[k] for k in set(LS.LABEL_FIELDS) | {"coords_xy_mm", "Ng", "params_json", "reference_file", "sample_index"} if k in d.files}
        idx = F.K.sample_index(sample)
        sr = F.V.solve(pop)
        spec = ({"set": "t27val", "idx": idx, "seed": np.random.SeedSequence([20261125, idx]),
                 "t_total": 60.0, "alpha": 0.0, "noise_seed": None, "col": 0.0, "nb_p": 0.0,
                 "rho": 0.0, "nb_seed": None, "c_seed": None, "draws": {"white_base": 20261125}}
                if kind == "val" else F.spec_for(ts, idx))
        a3, _ = F.Y.simulate_record(sr, spec)
        a3 = np.asarray(a3, float)
        stored = (ROOT / "data/T13/trainval_N2000/samples" if kind == "val" else F.set_dir(ts)) / sample
        with np.load(stored, allow_pickle=True) as d:
            diff = float(np.max(abs(SP.node_psd_features(a3, float(F.SIM.FS)) - d["x_psd"])))
        target = LS.override_payload(raw, labels)
        rows = evaluate(a3, np.asarray(raw["coords_xy_mm"], float), np.asarray(sr["is_sup"], bool), target,
                        params, np.asarray(sr["freqs"], float), theta)
    for row in rows:
        row.update(sample=sample, Ng=int(params["Ng"]), study=ts, level=level, idx=idx,
                   x_psd_maxdiff=diff, seconds=time.perf_counter() - t0)
    return rows


def output(a):
    return ROOT / "results/T29_fdd_plain" / ("_mock" if a.mock else "")


def selected(a, out):
    if a.theta is not None:
        return float(a.theta)
    p = out / "val/chosen.json"
    if not p.exists():
        raise RuntimeError(f"{p} missing: run val first or pass --theta")
    return float(json.loads(p.read_text())["chosen"]["theta"])


def run_tasks(tasks, a):
    rows = []
    with ProcessPoolExecutor(max_workers=a.workers, initializer=worker_init) as pool:
        for i, result in enumerate(pool.map(one, tasks, chunksize=2), 1):
            rows.extend(result)
            if i % 50 == 0 or i == len(tasks):
                print(f"{i}/{len(tasks)}", flush=True)
    return pd.DataFrame(rows)


def write_rows(folder, rows):
    folder.mkdir(parents=True, exist_ok=True)
    rows.to_csv(folder / "fdd_rows.csv.gz", index=False)
    maxdiff = float(rows.x_psd_maxdiff.max())
    meta = {"structures": int(rows["sample"].nunique()), "rows": len(rows), "x_psd_maxdiff": maxdiff,
            "mean_structure_s": float(rows.groupby("sample").seconds.first().mean()), "record_gate_pass": maxdiff <= TOL}
    (folder / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=2))
    return 0 if meta["record_gate_pass"] else 1


def step(a):
    out = output(a)
    # Validation prominence grid unless --thetas (the original grid ends at 0.8, which the first validation chose,
    # i.e. the choice sat on the grid edge; the extended grid makes the chosen prominence an interior choice)
    theta = (tuple(a.thetas) if a.thetas else tuple(F.THETAS)) if a.step == "val" else (selected(a, out),)
    if a.step == "val":
        names = (D.SPLITS_V2 / "N2000_val.txt").read_text().split()
        names = names[:a.limit or len(names)]
        rows = run_tasks([("val", "val", "val", n, a.labels, theta) for n in names], a)
        folder = out / "val"
        rc = write_rows(folder, rows)
        rank = rows[rows.method == "rank"]
        grid = rank.groupby("theta", as_index=False).agg(correct=("correct", "mean"), mac=("mac", "mean"))
        grid = grid.sort_values(["correct", "mac"], ascending=False)
        grid.to_csv(folder / "grid.csv", index=False)
        best = grid.iloc[0]
        old = grid[np.isclose(grid.theta, .8)].iloc[0]
        choice = {"rule": "maximum correct target-mode share; mean MAC breaks ties", "n":len(names),
                  "grid": [float(t) for t in sorted(theta)],
                  "chosen":{"theta":float(best.theta),"correct":float(best.correct),"mac":float(best.mac)},
                  "theta_0.8":{"correct":float(old.correct),"mac":float(old.mac)}}
        (folder / "chosen.json").write_text(json.dumps(choice, indent=2), encoding="utf-8")
        print(json.dumps(choice, indent=2))
        return rc
    if a.step in ("ec17", "ec36", "out", "sealed"):
        levels = EC17 if a.step == "ec17" else EC36 if a.step == "ec36" else ("baseline",)
        folder = out / a.step
        parts = []
        for level in levels:
            if a.step == "ec36" and level == "baseline":
                p = out / "ec17/fdd_rows.csv.gz"
                if not p.exists(): raise RuntimeError("run ec17 before ec36")
                part = pd.read_csv(p)
                part = part[part.level == "baseline"].copy()
                part["study"] = "ec36"
            else:
                files = (sorted((ROOT / "data/T24_unseen_out/samples").glob("*.npz")) if a.step == "out"
                         else sorted((ROOT / "data/T26_sealed_in/samples").glob("*.npz")) if a.step == "sealed"
                         else ECS.level_files(a.step, level, False))
                if a.limit: files = files[:a.limit]
                if not files: raise RuntimeError(f"no files for {a.step}/{level}")
                part = run_tasks([("ec", a.step, level, p, a.labels, theta) for p in files], a)
            parts.append(part)
        return write_rows(folder, pd.concat(parts, ignore_index=True))
    if a.step == "robust":
        names = F.names(None)[:a.limit or 500]
        parts = []
        sets = (R.REF,) + tuple(R.ALL_SETS)
        for ts in sets:
            parts.append(run_tasks([("robust", ts, ts, n, a.labels, theta) for n in names], a))
        rows = pd.concat(parts, ignore_index=True)
        return write_rows(out / "robust", rows)
    return report(a)


def report(a):
    out = output(a)
    tables = []
    paired = []
    per_mode = []  # added 2026-12-08: paired per-mode MAC contrasts and structure counts
    by_outcome = []  # added 2026-12-08: the MAC contrast split by whether FDD labelled all four slots correctly
    changes = []
    study_deltas = []
    robust_difference = []
    for study in ("ec17", "out", "sealed", "ec36", "robust"):
        path = out / study / "fdd_rows.csv.gz"
        if study == "sealed" and not path.exists():
            print(f"[note] no {path}: sealed-set FDD not run; reported without it")
            continue
        if not path.exists(): raise RuntimeError(f"missing {path}")
        rows = pd.read_csv(path)
        for (level, method), q in rows.groupby(["level", "method"], sort=False):
            lab = q[q.labelled.astype(bool)]
            item = {"study":study,"level":level,"method":method,"n":q['sample'].nunique(),
                    "mean_mac":q.mac.mean(),"freq_mae_hz":lab.freq_abs_err_hz.mean(),
                    "labelled":len(lab),"wrong_mode":int((q.cause=='wrong_mode').sum()),
                    "empty":int((q.cause=='empty').sum()),"not_identified":int((q.cause!='correct').sum())}
            for mode in MODES:
                z = q[q['mode']==mode]
                item[f"mac_{mode}"] = z.mac.mean()
                item[f"ferr_{mode}_hz"] = z.freq_abs_err_hz.mean()
                item[f"wrong_{mode}"] = int((z.cause=='wrong_mode').sum())
                item[f"empty_{mode}"] = int((z.cause=='empty').sum())
            item['torsion_identified'] = int(sum((z.set_index('mode').loc['T1','mac']>.8 and z.set_index('mode').loc['T2','mac']>.8)
                                                  for _,z in q.groupby('sample')))
            tables.append(item)
        # Pair only rows with available network tables; a mock subset still joins by sample.
        source = (T27 / ('ec17_truncation' if study=='ec17' else 'ec36_support') / 'network_rows.csv.gz' if study in ('ec17','ec36')
                  else T27 / 'score/T24_unseen_out/per_sample.csv.gz' if study=='out'
                  else T27 / 'score/T26_sealed_in/per_sample.csv.gz' if study=='sealed' else None)
        for level, q in rows[rows.method=='rank'].groupby('level'):
            # Pairing rule (2026-12-07, every study alike): MAC over all four slots of every structure, an empty FDD
            # slot scoring 0; frequency error per structure over the slots FDD labelled, for FDD and for the network
            # alike (the network's per-mode errors on the same slots). No structure is dropped for an empty slot
            # (the first version dropped them for ec17/ec36, which removed FDD's failures from the comparison).
            f = q.groupby(['sample','Ng']).agg(mac=('mac','mean'),ferr=('freq_abs_err_hz','mean')).reset_index()
            lab = q.pivot(index='sample', columns='mode', values='labelled').astype(bool)[list(MODES)]
            if study=='robust': source = T27 / 'robust' / level / 'per_sample.csv.gz'
            if source is None or not source.exists(): continue
            net = pd.read_csv(source)
            net = net[(net.group=='t27_main_N2000') & (net.ckpt=='best_model')]
            if 'level' in net.columns: net=net[net.level==level]
            err = net.groupby('sample')[[f'freq_abs_err_{m}_hz' for m in MODES]].mean()
            err.columns = list(MODES)
            same = err.reindex(lab.index).where(lab).mean(axis=1)
            nm = net.groupby('sample')[[f'mac_{m}' for m in MODES]].mean(); nm.columns = list(MODES)
            fm = q.pivot(index='sample', columns='mode', values='mac')[list(MODES)]
            net = net.groupby('sample').agg(nmac=('mac_mean','mean'),nferr_all=('freq_mae_hz','mean')).reset_index()
            net['nferr'] = net['sample'].map(same)
            j = f.merge(net,on='sample')
            for metric, x, y in [('mac','nmac','mac'),('freq_mae_hz','nferr','ferr')]:
                v=(j[x]-j[y]).to_numpy(float)
                valid=np.isfinite(v)
                lo,hi=D.strat_boot(v[valid],j.Ng.to_numpy()[valid]) if valid.any() else (np.nan,np.nan)
                ahead = v[valid] > 0 if metric == 'mac' else v[valid] < 0
                behind = v[valid] < 0 if metric == 'mac' else v[valid] > 0
                paired.append(dict(study=study,level=level,metric=metric,n=int(valid.sum()),network_minus_fdd=float(np.mean(v[valid])) if valid.any() else np.nan,lo=lo,hi=hi,
                                   network_ahead=int(ahead.sum()),fdd_ahead=int(behind.sum())))
            ng_of = f.set_index('sample').Ng
            allok = q.groupby('sample').cause.apply(lambda c: bool((c == 'correct').all()))
            dm = (j.set_index('sample').nmac - j.set_index('sample').mac)
            for name, sel in (('all four slots correct', allok), ('a slot wrong or empty', ~allok)):
                d = dm.reindex(sel[sel].index).dropna(); v = d.to_numpy(float)
                lo,hi = D.strat_boot(v, ng_of.reindex(d.index).to_numpy()) if v.size else (np.nan,np.nan)
                by_outcome.append(dict(study=study,level=level,fdd_outcome=name,n=int(v.size),
                                       network_minus_fdd_mac=float(v.mean()) if v.size else np.nan,lo=lo,hi=hi,
                                       network_ahead=int((v > 0).sum()),fdd_ahead=int((v < 0).sum())))
            for m in MODES:
                d = (nm[m].reindex(fm.index) - fm[m]).dropna()
                v = d.to_numpy(float); g = ng_of.reindex(d.index).to_numpy()
                lo,hi = D.strat_boot(v,g) if v.size else (np.nan,np.nan)
                per_mode.append(dict(study=study,level=level,mode=m,n=int(v.size),network_minus_fdd=float(v.mean()) if v.size else np.nan,
                                     lo=lo,hi=hi,network_ahead=int((v > 0).sum()),fdd_ahead=int((v < 0).sum())))
        if study == 'robust':
            rank = rows[rows.method == 'rank']
            ref = rank[rank.level == R.REF].groupby(['sample','Ng']).agg(mac=('mac','mean'), ferr=('freq_abs_err_hz','mean')).reset_index()
            for level, q in rank.groupby('level'):
                cur = q.groupby(['sample','Ng']).agg(mac=('mac','mean'), ferr=('freq_abs_err_hz','mean')).reset_index()
                j = cur.merge(ref, on=['sample','Ng'],suffixes=('_set','_ref'))
                for metric in ('mac','ferr'):
                    v = (j[f'{metric}_set']-j[f'{metric}_ref']).to_numpy(float)
                    valid = np.isfinite(v)
                    lo,hi = D.strat_boot(v[valid],j.Ng.to_numpy()[valid]) if valid.any() else (np.nan,np.nan)
                    changes.append(dict(test_set=level,metric=metric,n=int(valid.sum()),delta=float(v[valid].mean()) if valid.any() else np.nan,lo=lo,hi=hi))
                def net_table(ts):
                    p = T27 / 'robust' / ts / 'per_sample.csv.gz'
                    z = pd.read_csv(p)
                    z = z[(z.group == 't27_main_N2000') & (z.ckpt == 'best_model')]
                    return z.groupby('sample').agg(nmac=('mac_mean','mean'),nferr=('freq_mae_hz','mean')).reset_index()
                nr = net_table(R.REF)
                ns = net_table(level)
                jn = j.merge(nr,on='sample').merge(ns,on='sample',suffixes=('_ref','_set'))
                for metric,net_metric in (('mac','nmac'),('ferr','nferr')):
                    v = ((jn[f'{net_metric}_set']-jn[f'{net_metric}_ref'])-
                         (jn[f'{metric}_set']-jn[f'{metric}_ref'])).to_numpy(float)
                    valid = np.isfinite(v)
                    lo,hi = D.strat_boot(v[valid],jn.Ng.to_numpy()[valid]) if valid.any() else (np.nan,np.nan)
                    robust_difference.append(dict(test_set=level,metric=metric,n=int(valid.sum()),
                                                  network_delta_minus_fdd_delta=float(v[valid].mean()) if valid.any() else np.nan,lo=lo,hi=hi))
        if study in ('ec17', 'ec36'):
            rank = rows[rows.method == 'rank']
            base = rank[rank.level == 'baseline']
            ref = base.groupby(['sample','Ng']).agg(mac=('mac','mean'),ferr=('freq_abs_err_hz','mean')).reset_index()
            for level, q in rank.groupby('level'):
                cur = q.groupby(['sample','Ng']).agg(mac=('mac','mean'),ferr=('freq_abs_err_hz','mean')).reset_index()
                j = cur.merge(ref,on=['sample','Ng'],suffixes=('_set','_ref'))
                for metric in ('mac','ferr'):
                    v=(j[f'{metric}_set']-j[f'{metric}_ref']).to_numpy(float)
                    valid=np.isfinite(v)
                    lo,hi=D.strat_boot(v[valid],j.Ng.to_numpy()[valid]) if valid.any() else (np.nan,np.nan)
                    study_deltas.append(dict(study=study,level=level,metric=metric,n=int(valid.sum()),delta=float(v[valid].mean()) if valid.any() else np.nan,lo=lo,hi=hi))
    summary=pd.DataFrame(tables)
    comparison=pd.DataFrame(paired)
    change_table=pd.DataFrame(changes)
    delta_table=pd.DataFrame(study_deltas)
    robust_difference_table=pd.DataFrame(robust_difference)
    summary.to_csv(out/'summary.csv',index=False)
    comparison.to_csv(out/'network_vs_fdd.csv',index=False)
    per_mode_table=pd.DataFrame(per_mode)
    per_mode_table.to_csv(out/'network_vs_fdd_per_mode.csv',index=False)
    by_outcome_table=pd.DataFrame(by_outcome)
    by_outcome_table.to_csv(out/'network_vs_fdd_by_outcome.csv',index=False)
    change_table.to_csv(out/'robust_delta.csv',index=False)
    delta_table.to_csv(out/'ec_delta.csv',index=False)
    robust_difference_table.to_csv(out/'robust_network_delta_minus_fdd_delta.csv',index=False)
    (out/'.gitignore').write_text('*.csv.gz\n_mock/\n_gate/\n',encoding='utf-8',newline='\n')
    files=sorted(out.rglob('*.csv.gz'))
    with (out/'LOCAL_TABLES.tsv').open('w',encoding='utf-8') as h:
        h.write('path\tbytes\tsha256\n')
        for p in files:
            h.write(f'{p.relative_to(out).as_posix()}\t{p.stat().st_size}\t{hashlib.sha256(p.read_bytes()).hexdigest()}\n')
    rule=json.loads((out/'val/chosen.json').read_text())
    def md(frame):
        columns = list(frame.columns)
        lines = ['| ' + ' | '.join(columns) + ' |', '| ' + ' | '.join(['---'] * len(columns)) + ' |']
        for row in frame.itertuples(index=False, name=None):
            lines.append('| ' + ' | '.join('' if pd.isna(x) else f'{x:.4f}' if isinstance(x, float) else str(x) for x in row) + ' |')
        return '\n'.join(lines)
    text=['# T29 plain rank-labelled FDD','', 'Generated by `pipeline/t29_fdd_plain.py --step report`.','',
          f"Validation: {rule['rule']}; chosen theta {rule['chosen']}; theta 0.8 {rule['theta_0.8']}.",'',
          'The rank labeller uses outer-girder phase and frequency order; nothing population-derived. Shape: the cross-spectrum row of the node with the largest auto-spectrum at the peak bin; MAC on the deck nodes against the target. ','',
          'An empty slot has MAC 0 and missing frequency error; frequency MAE averages labelled slots only.','',
          'EC-36 uses the same available structures at each level as the stored T27 network rows; baseline is EC-17 baseline. Paired comparisons (every study): MAC over all four slots of every structure, an empty FDD slot scoring 0; frequency error per structure over the slots FDD labelled, for FDD and for the network alike (the network errors on the same slots); a structure with no labelled slot drops out of the frequency comparison only (n per row).','',
          '## FDD summary','',md(summary),'','## Paired network minus FDD','',
          'network_ahead / fdd_ahead: structures on which the network / FDD is the more accurate (higher MAC; lower frequency error on the same slots).','',
          md(comparison),'','## Paired network minus FDD, per mode (MAC; an empty FDD slot scores 0)','',md(per_mode_table),'',
          '## Paired network minus FDD (MAC), by FDD outcome on the structure','',md(by_outcome_table),'']
    text += ['## Robustness change versus paper_varexc','',md(change_table),'']
    text += ['## EC change versus baseline (FDD; MAC over four slots, an empty slot 0; structures admitted at the level)','',md(delta_table),'']
    text += ['## Network change minus FDD change versus paper_varexc','',md(robust_difference_table),'']
    (out/'README.md').write_text('\n'.join(text),encoding='utf-8')
    print(summary.to_string(index=False)); print(comparison.to_string(index=False))
    return 0


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--step',choices=('val','ec17','out','sealed','ec36','robust','report'),required=True)
    ap.add_argument('--limit',type=int)
    ap.add_argument('--workers',type=int,default=12)
    ap.add_argument('--labels',choices=('v2','orig'),default='v2')
    ap.add_argument('--theta',type=float)
    ap.add_argument('--thetas',type=float,nargs='+',help='val step only: prominence grid (default E19 THETAS)')
    ap.add_argument('--mock',action='store_true')
    a=ap.parse_args()
    if not 1<=a.workers<=12: ap.error('workers must be 1..12')
    return step(a)


if __name__=='__main__':
    sys.exit(main())
