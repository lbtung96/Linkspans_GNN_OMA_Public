"""EC-28: connectivity, clamped propagation convergence, and network sensitivity."""
from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import torch
import d_common as D
import d_sparse as SP
import phase3_utils as P
from scipy.signal import get_window
from simulate_uniform_inertial_u3_white_noise import (WELCH_NFFT, WELCH_NOVERLAP, WELCH_NPERSEG,
    normalize_rows_by_max_abs, welch_all_nodes)

OUT = D.REPO / 'results/T27_downstream_orient/ec28_propagation'
KS = (12, 25, 50, 100, 200, 400)
NETS = [f't27_main_N2000_s{s}' for s in (123, 124, 125)]

def reachable(ei, n, sensors):
    seen = set(map(int, sensors)); todo = list(seen)
    adj = [[] for _ in range(n)]
    for a, b in ei.T:
        adj[int(a)].append(int(b)); adj[int(b)].append(int(a))
    for a in todo:
        for b in adj[a]:
            if b not in seen:
                seen.add(b); todo.append(b)
    return len(seen)

def propagate(raw, sensors, ei, n, k):
    x = np.zeros((n, raw.shape[1]), dtype=np.float32)
    x[sensors] = raw.astype(np.float32)
    mask = torch.zeros(n, dtype=torch.bool); mask[sensors] = True
    return P.feature_propagation(torch.from_numpy(x), mask, torch.from_numpy(ei), n, n_iter=k).numpy()

def snapshots(raw, sensors, ei, n, ks):
    x = np.zeros((n, raw.shape[1]), dtype=np.float32); x[sensors] = raw.astype(np.float32)
    xt = torch.from_numpy(x); mask = torch.zeros(n, dtype=torch.bool); mask[sensors] = True
    adj = P._propagation_matrix(torch.from_numpy(ei), n)
    out = torch.zeros_like(xt); out[mask] = xt[mask]
    wanted = set(ks); result = {}
    for i in range(1, max(wanted)+1):
        out = torch.sparse.mm(adj, out); out[mask] = xt[mask]
        if i in wanted: result[i] = out.numpy().copy()
    return result

def run():
    import h_common as H
    import simulate_uniform_inertial_u3_white_noise as SIM
    import s5_zeroshot as S5
    import fr_edge_modes
    import s6_decomposition as S6
    import u_decomposition as U
    import field_features as F
    from generate_population_dataset_modes4 import _parse_params_json
    from scipy import signal
    torch.set_num_threads(2)
    OUT.mkdir(parents=True, exist_ok=True)
    S2, S3 = SP._e14()
    models = {}
    for net in NETS:
        model, fs, ns, _ = D.load_net(D.resolve_run(net), 'best_model')
        models[net] = (model, fs, ns)
    sparse_ref = {(r['net'], r['sample'], r['variant']): r for r in D.read_csv(
        D.REPO/'results/T27_downstream_orient/sparse/paper_varexc/per_sample.csv.gz') if r['net'] in NETS}
    conv, scores, connectivity = [], [], []
    gate = 0.
    files = D.test_files('paper_varexc', label_set='v2')
    for ii, path in enumerate(files, 1):
        with np.load(path, allow_pickle=True) as d:
            params = _parse_params_json(d)
            ei = d['edge_index'].astype(np.int64); xy = d['coords_xy_mm']; orient = fr_edge_modes.orientation(d)
            freq = d['freq_bins_hz']; n = d['graph_node_ids'].size
        seed = np.random.SeedSequence([20261126, D.sample_index(path.name)])
        sim = H.resimulate_payload(path, seed, t_total=60.)
        a3 = sim['a3']; fs = 1/SIM.DT
        target_graph, ft = D.load_dataset([path], 'geom_orient', 'v2')[0]
        y = target_graph.ndata['y'].numpy(); yf = ft.numpy().reshape(-1)
        for family in ('outer', 'all'):
            for level in (1, 2, 3):
                sensors = S3.station_nodes(xy, params, level, family)
                name = f'{family}_n{level}'
                got = reachable(ei, n, sensors)
                connectivity.append(dict(domain='development', graph=path.name, layout=name, nodes=n,
                                         sensors=len(sensors), reached=got))
                if got != n: raise RuntimeError(f'unreachable {path.name} {name}: {got}/{n}')
                _, raw = welch_all_nodes(a3[sensors], fs, get_window('hamming', WELCH_NPERSEG, fftbins=True),
                    nperseg=WELCH_NPERSEG, noverlap=WELCH_NOVERLAP, nfft=WELCH_NFFT)
                props = snapshots(raw, sensors, ei, n, set(KS + tuple(2*j for j in KS) + (500,)))
                for k in KS:
                    v = np.linalg.norm(props[2*k].astype(float)-props[k].astype(float))/max(np.linalg.norm(props[k]), 1e-30)
                    conv.append(dict(domain='development', graph=path.name, layout=name, K=k, relative_change=v))
                for k in (50, 200, 500):
                    p = props[k]
                    x = normalize_rows_by_max_abs(p.astype(np.float64))[0][:, :400]
                    for net, (model, fstats, nstats) in models.items():
                        pred, f = S5.infer(model, fstats, nstats, ei, x, orient, n)
                        row = dict(domain='development', graph=path.name, layout=name, K=k, net=net,
                                   Ng=int(params['Ng']))
                        for j, mode in enumerate(D.MODES):
                            row[f'mac_{mode}'] = D.mac(pred[:, j], y[:, j]); row[f'ferr_{mode}'] = abs(f[j]-yf[j])
                        scores.append(row)
                        if k == 50:
                            ref = sparse_ref[(net, path.name, name)]
                            gate = max(gate, *(abs(row[f'mac_{m}']-float(ref[f'mac_{m}'])) for m in D.MODES))
        if ii % 25 == 0: print(f'development {ii}/{len(files)} gate {gate:.2g}', flush=True)
    # Field inputs use the production builder's filtered sensor records and 128-Hz Welch spectra.
    grid = P.load_training_freq_grid()
    for bridge in D.C.LOOCV:
        pkg = P.load_graph_package(bridge, graph_root=str(F.GRAPH_ROOT))
        ei = pkg['edge_index'].astype(np.int64); sensors = pkg['sensor_node_indices'].astype(int)
        n = pkg['node_coords_xy_mm'].shape[0]
        got = reachable(ei, n, sensors)
        connectivity.append(dict(domain='field', graph=bridge, layout='measured', nodes=n,
                                 sensors=len(sensors), reached=got))
        if got != n: raise RuntimeError(f'unreachable field {bridge}: {got}/{n}')
        field = np.load(D.C.FIELD_OUTPUTS/bridge/'data/field_modal_filtering_outputs.npz')
        fs = float(2*field['freq_hz'][-1]); u = field['raw_u3_timeseries_clean'].astype(float).T
        bp = P.bandpass_filter(u, fs, f_low=F.BANDPASS_F_LOW, f_high=F.BANDPASS_F_HIGH)
        fn, raw = F.welch_psd_rows(bp, fs)
        props = snapshots(raw, sensors, ei, n, set(KS + tuple(2*j for j in KS)))
        for k in KS:
            v = np.linalg.norm(props[2*k].astype(float)-props[k].astype(float))/max(np.linalg.norm(props[k]), 1e-30)
            conv.append(dict(domain='field', graph=bridge, layout='measured', K=k, relative_change=v))
        # The field builder interpolates before row normalization.
        for k in (50, 200):
            x = normalize_rows_by_max_abs(F.to_training_grid(fn, props[k].astype(float), grid))[0].astype(np.float32)
            if k == 50:
                stored = np.load(D.REPO/'data/field_inputs_v2/phase3_corrected'/bridge/'phase3_dataset_corrected.npz')
                dx = float(np.max(np.abs(x-stored['x_psd'])))
                if dx > 1e-6: raise RuntimeError(f'field input gate {bridge}: {dx}')
            # Field scores against SSI; case (b) is handled by the matching FE hybrid graph below.
            d = np.load(D.REPO/'data/field_inputs_v2/phase3_corrected'/bridge/'phase3_dataset_corrected.npz')
            orient = fr_edge_modes.orientation(pkg)
            for net, (model, fstats, nstats) in models.items():
                pred, f = S5.infer(model, fstats, nstats, ei, x, orient, n)
                row = dict(domain='field_c', graph=bridge, layout='measured', K=k, net=net)
                for j, mode in enumerate(D.MODES):
                    row[f'mac_{mode}'] = D.mac(pred[sensors,j], d['y_mode_shape_ssi'][:,j])
                    row[f'ferr_{mode}'] = abs(f[j]-d['y_freq_hz'].reshape(-1)[j])
                scores.append(row)
    D.write_csv(OUT/'convergence.csv', conv)
    D.write_csv(OUT/'connectivity.csv', connectivity)
    D.write_csv(OUT/'scores.csv', scores)
    D.write_json(OUT/'gates.json', dict(sparse_mac_max_abs_diff=gate, sparse_pass=gate<1e-6,
                                      connected=all(r['reached']==r['nodes'] for r in connectivity)))
    if gate >= 1e-6: raise RuntimeError(f'sparse gate failed: {gate}')
    print('done', len(conv), len(scores), gate)

def summarize():
    import hashlib
    from collections import defaultdict
    import s6_decomposition as S6
    S2,S3=SP._e14()
    conn=[r for r in D.read_csv(OUT/'connectivity.csv') if r['domain']!='field_layout']
    for bridge in D.C.LOOCV:
        pkg=P.load_graph_package(bridge,graph_root=str(S6.GRAPH_ROOT))
        ei=pkg['edge_index'].astype(np.int64); n=pkg['node_coords_xy_mm'].shape[0]
        params=S6._build_params(bridge)
        for family in ('outer','all'):
            for level in (1,2,3):
                sensors=S3.station_nodes(pkg['node_coords_xy_mm'],params,level,family)
                got=reachable(ei,n,sensors)
                conn.append(dict(domain='field_layout',graph=bridge,layout=f'{family}_n{level}',
                                 nodes=n,sensors=len(sensors),reached=got))
                if got!=n: raise RuntimeError(f'unreachable field layout {bridge} {family} n{level}')
    D.write_csv(OUT/'connectivity.csv',conn)
    conv = D.read_csv(OUT/'convergence.csv'); scores = D.read_csv(OUT/'scores.csv')
    cgroup=defaultdict(list)
    for r in conv: cgroup[(r['domain'],r['layout'],int(r['K']))].append(float(r['relative_change']))
    cr=[dict(domain=a,layout=b,K=k,n=len(v),median=float(np.median(v)),maximum=max(v))
        for (a,b,k),v in sorted(cgroup.items())]
    D.write_csv(OUT/'convergence_summary.csv',cr)
    lookup={(r['domain'],r['graph'],r['layout'],r['net'],int(r['K'])):r for r in scores}
    sr=[]
    for domain,layout in sorted({(r['domain'],r['layout']) for r in scores}):
        graphs=sorted({r['graph'] for r in scores if r['domain']==domain and r['layout']==layout})
        for k in (200,500) if domain=='development' else (200,):
            for metric in [f'mac_{m}' for m in D.MODES]+[f'ferr_{m}' for m in D.MODES]+['mac_mean','freq_mae_hz']:
                def value(r):
                    if metric=='mac_mean': return np.mean([float(r[f'mac_{m}']) for m in D.MODES])
                    if metric=='freq_mae_hz': return np.mean([float(r[f'ferr_{m}']) for m in D.MODES])
                    return float(r[metric])
                vals=[]; base=[]; ng=[]
                for g in graphs:
                    x=[value(lookup[(domain,g,layout,net,k)]) for net in NETS if (domain,g,layout,net,k) in lookup]
                    y=[value(lookup[(domain,g,layout,net,50)]) for net in NETS if (domain,g,layout,net,50) in lookup]
                    if len(x)==3 and len(y)==3:
                        vals.append(np.mean(x)); base.append(np.mean(y))
                        ng.append(int(lookup[(domain,g,layout,NETS[0],50)].get('Ng') or 0))
                if not vals: continue
                delta=np.array(vals)-np.array(base)
                if domain=='development': lo,hi=D.strat_boot(delta,np.array(ng))
                else: lo=hi=float('nan')
                seed_means=[float(np.mean([value(lookup[(domain,g,layout,net,k)]) for g in graphs])) for net in NETS]
                sr.append(dict(domain=domain,layout=layout,K=k,metric=metric,n=len(vals),
                    baseline=float(np.mean(base)),value=float(np.mean(vals)),delta=float(np.mean(delta)),lo=lo,hi=hi,
                    seed_min=min(seed_means),seed_max=max(seed_means)))
    D.write_csv(OUT/'score_summary.csv',sr)
    decomp={(r['net'],r['structure'],r['mode']):r for r in D.read_csv(
        D.REPO/'results/T27_downstream_orient/decomp/decomposition.csv.gz')
        if r['net'] in NETS and r['variant']=='zeroshot_hybrid'}
    field_gate=0.
    for r in scores:
        if r['domain']!='field_c' or int(r['K'])!=50: continue
        for mode in D.MODES:
            rr=decomp[(r['net'],r['graph'],mode)]
            field_gate=max(field_gate,abs(float(r[f'mac_{mode}'])-float(rr['mac_vs_ssi_sensor_nodes'])),
                abs(float(r[f'ferr_{mode}'])-abs(float(rr['pred_freq_hz'])-float(rr['ssi_freq_hz']))))
    (OUT/'.gitignore').write_text('connectivity.csv\nconvergence.csv\nscores.csv\n',encoding='utf-8')
    lines=['file\tbytes\tsha256']
    for name in ('connectivity.csv','convergence.csv','scores.csv'):
        p=OUT/name; lines.append(f'{name}\t{p.stat().st_size}\t{hashlib.sha256(p.read_bytes()).hexdigest()}')
    (OUT/'LOCAL_TABLES.tsv').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    gates=__import__('json').loads((OUT/'gates.json').read_text())
    gates['field_c_max_abs_diff']=field_gate; gates['field_c_pass']=field_gate<1e-6
    D.write_json(OUT/'gates.json',gates)
    if not gates['field_c_pass']: raise RuntimeError(f'field (c) gate failed: {field_gate}')
    key_rows=[r for r in sr if r['domain']=='development' and r['K']==200 and r['metric'] in ('mac_mean','freq_mae_hz')]
    mac_drop=min((r for r in key_rows if r['metric']=='mac_mean'),key=lambda r:r['delta'])
    freq_rise=max((r for r in key_rows if r['metric']=='freq_mae_hz'),key=lambda r:r['delta'])
    dev50=[r for r in cr if r['domain']=='development' and r['K']==50]
    dev200=[r for r in cr if r['domain']=='development' and r['K']==200]
    field50=next(r for r in cr if r['domain']=='field' and r['K']==50)
    (OUT/'README.md').write_text('# EC-28 propagation convergence\n\n'
       'Clamped symmetric degree-normalized adjacency; measured nodes reset each iteration. '
       'The orientation-edge main network propagates node PSDs only. Default K = 50. '
       'Development layouts: outer/all girders, 1–3 stations per girder. '
       'Relative Frobenius change is ||X(2K)-X(K)||F/||X(K)||F before row normalization.\n\n'
       f"Connectivity: {len(set(r['graph'] for r in D.read_csv(OUT/'connectivity.csv') if r['domain']=='development'))} development graphs and 9 field graphs, all reached: {gates['connected']}. "
       f"Sparse MAC reproduction maximum difference: {gates['sparse_mac_max_abs_diff']:.3g}; gate < 1e-6: {gates['sparse_pass']}. "
       f"Field (c) reproduction maximum difference: {gates['field_c_max_abs_diff']:.3g}; gate < 1e-6: {gates['field_c_pass']}.\n\n"
       f"Development input relative-change medians across layouts: K=50 {min(r['median'] for r in dev50):.4f}–{max(r['median'] for r in dev50):.4f}; "
       f"K=200 {min(r['median'] for r in dev200):.4f}–{max(r['median'] for r in dev200):.4f}. "
       f"Field measured-layout K=50 median {field50['median']:.4f}, maximum {field50['maximum']:.4f}. "
       f"Largest K=200 versus K=50 mean MAC change: {mac_drop['layout']} {mac_drop['delta']:+.4f} "
       f"(95% bootstrap {mac_drop['lo']:+.4f} to {mac_drop['hi']:+.4f}); "
       f"largest frequency-MAE increase: {freq_rise['layout']} {freq_rise['delta']:+.4f} Hz "
       f"(95% bootstrap {freq_rise['lo']:+.4f} to {freq_rise['hi']:+.4f}).\n\n"
       'See convergence_summary.csv and score_summary.csv for all values and bootstrap intervals. '
       'Intervals resample development structures within Ng; three seeds are averaged first. '
       'Local per-structure tables and checksums are listed in LOCAL_TABLES.tsv.\n',encoding='utf-8')

if __name__ == '__main__':
    if '--check-layouts' in sys.argv:
        import s6_decomposition as S6
        _,S3=SP._e14()
        for bridge in D.C.LOOCV:
            pkg=P.load_graph_package(bridge,graph_root=str(S6.GRAPH_ROOT)); params=S6._build_params(bridge)
            ei=pkg['edge_index'].astype(np.int64); n=pkg['node_coords_xy_mm'].shape[0]
            for family in ('outer','all'):
                for level in (1,2,3):
                    sensors=S3.station_nodes(pkg['node_coords_xy_mm'],params,level,family)
                    if reachable(ei,n,sensors)!=n: raise RuntimeError(f'{bridge} {family} {level} unreachable')
        print('all nine field graphs x six layouts connected')
    elif '--summarize' in sys.argv: summarize()
    else: run()
