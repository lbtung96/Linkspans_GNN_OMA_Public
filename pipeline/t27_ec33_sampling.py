"""EC-33: paired 200-Hz training and 128-Hz field sampling paths on FE bridge records."""
from __future__ import annotations
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import torch
from scipy.signal import resample_poly
import d_common as D
import u_decomposition as U
import s6_decomposition as S6
import phase3_utils as P
import fr_edge_modes
import t27_ec28_propagation as E28

OUT = D.REPO/'results/T27_downstream_orient/ec33_sampling'
NETS = [f't27_main_N2000_s{s}' for s in (123,124,125)]

def run():
    torch.set_num_threads(2)
    import field_features as F
    OUT.mkdir(parents=True, exist_ok=True)
    grid = P.load_training_freq_grid()
    models = {}
    for net in NETS:
        rd = D.resolve_run(net); ck = rd/'checkpoints/best_model.pt'
        model, checkpoint = S6.load_trained_model_checkpoint(ck, device=S6.DEVICE)
        model.eval()
        fstats = S6.load_frequency_normalization(checkpoint_path=ck, checkpoint=checkpoint, run_dir=rd)
        models[net] = (model, fstats)
    ref = {(r['net'],r['structure'],r['record'],r['mode']):r for r in
           D.read_csv(D.REPO/'results/T27_downstream_orient/decomp/decomposition.csv.gz')
           if r['variant']=='prop_hybrid' and r['net'] in NETS}
    rows=[]; checks=[]; b_rows=[]; c_rows=[]; gate=0.
    for bridge in D.C.LOOCV:
        params = S6._build_params(bridge)
        pkg = S6.load_graph_package(bridge, graph_root=str(S6.GRAPH_ROOT))
        ei = pkg['edge_index'].astype(np.int64)
        sensors = pkg['sensor_node_indices'].astype(int)
        nearest = pkg['nearest_fe_node_idx'].astype(int)
        n = pkg['node_coords_xy_mm'].shape[0]
        orient = fr_edge_modes.orientation(pkg)
        field_ds = np.load(D.C.REAL_FEATURES/bridge/'phase3_dataset_corrected.npz')
        field_record = np.load(D.C.FIELD_OUTPUTS/bridge/'data/field_modal_filtering_outputs.npz')
        field_fs = float(2*field_record['freq_hz'][-1])
        field_bp = P.bandpass_filter(field_record['raw_u3_timeseries_clean'].astype(float).T,
                     field_fs, f_low=F.BANDPASS_F_LOW, f_high=F.BANDPASS_F_HIGH)
        field_fn, field_psd = F.welch_psd_rows(field_bp, field_fs)
        field_prop = E28.snapshots(field_psd, sensors, ei, n, (50,200))
        field_x = {k:F.normalize_rows_by_max_abs(F.to_training_grid(field_fn,v.astype(float),grid))[0].astype(np.float32)
                   for k,v in field_prop.items()}
        field_dx=float(np.max(np.abs(field_x[50]-field_ds['x_psd'])))
        if field_dx>1e-6: raise RuntimeError(f'field feature gate {bridge}: {field_dx}')
        fe_target_for_field = np.load(U.T19_DATA/f'{bridge}__r0.npz')['fe_target']
        for net,(model,fstats) in models.items():
            for k,x in field_x.items():
                pred,f = S6.infer(model,fstats,ei,x,orient,n)
                for j,mode in enumerate(D.MODES):
                    c_rows.append(dict(bridge=bridge,net=net,mode=mode,K=k,
                        mac_vs_ssi=S6.mac(pred[sensors,j],field_ds['y_mode_shape_ssi'][:,j]),
                        mac_vs_fe=S6.mac(pred[:len(fe_target_for_field),j],fe_target_for_field[:,j]),
                        ferr_vs_ssi_hz=abs(f[j]-field_ds['y_freq_hz'].reshape(-1)[j])))
        for record in U.OWN:
            bp, raw = S6.simulate_real(bridge, params, seed=U.record_seed(bridge, record))
            fs = float(raw['fs'])
            if abs(fs-200)>1e-8: raise RuntimeError(f'expected 200 Hz: {bridge} {fs}')
            z = np.load(U.T19_DATA/f'{bridge}__{record}.npz')
            a200 = S6.bandpass_filter(raw['a3'][nearest], fs,
                    f_low=S6.BANDPASS_F_LOW, f_high=S6.BANDPASS_F_HIGH)
            x200 = S6.corrected_node_features(a200, fs, grid, n_nodes=n,
                    sensor_idx=sensors, edge_index=ei, order='A', norm_range='grid')
            dx = float(np.max(np.abs(x200-z['x_prop'])))
            checks.append(dict(bridge=bridge,record=record,stored_x_max_abs_diff=dx))
            if dx>1e-5: raise RuntimeError(f'input gate {bridge} {record}: {dx}')
            # Score the bit-identical saved training-path input after verifying its reconstruction.
            x200 = z['x_prop']
            a128 = resample_poly(raw['a3'][nearest], 16, 25, axis=1)
            a128 = S6.bandpass_filter(a128, 128., f_low=S6.BANDPASS_F_LOW, f_high=S6.BANDPASS_F_HIGH)
            x128 = F.corrected_node_features(a128, 128., grid, n_nodes=n,
                    sensor_idx=sensors, edge_index=ei, order='A', norm_range='grid')
            fn, psd = F.welch_psd_rows(a200, fs)
            prop200 = E28.snapshots(psd, sensors, ei, n, (200,))[200]
            x200_k200 = F.to_training_grid(fn, prop200.astype(float), grid)
            x200_k200 = F.normalize_rows_by_max_abs(x200_k200)[0].astype(np.float32)
            rel = float(np.linalg.norm(x128.astype(float)-x200.astype(float))/max(np.linalg.norm(x200),1e-30))
            for net,(model,fstats) in models.items():
                results={}
                for label,x in (('train_200',x200),('field_128',x128)):
                    pred,f = S6.infer(model,fstats,ei,x,orient,n)
                    results[label]=(pred,f)
                pb,fb=S6.infer(model,fstats,ei,x200_k200,orient,n)
                p0,f0=results['train_200']; p1,f1=results['field_128']
                for j,mode in enumerate(D.MODES):
                    mac0 = S6.mac(p0[:len(z['fe_target']),j],z['fe_target'][:,j])
                    mac1 = S6.mac(p1[:len(z['fe_target']),j],z['fe_target'][:,j])
                    ferr0 = abs(f0[j]-z['fe_freq'][j]); ferr1=abs(f1[j]-z['fe_freq'][j])
                    r=ref[(net,bridge,record,mode)]
                    gate=max(gate,abs(mac0-float(r['mac_vs_fe_all_fe_nodes'])),abs(f0[j]-float(r['pred_freq_hz'])))
                    rows.append(dict(bridge=bridge,record=record,net=net,mode=mode,
                        mac_200=mac0,mac_128=mac1,delta_mac=mac1-mac0,
                        ferr_200_hz=ferr0,ferr_128_hz=ferr1,delta_ferr_hz=ferr1-ferr0,
                        delta_pred_freq_hz=float(f1[j]-f0[j]),relative_psd_l2=rel))
                    b_rows.append(dict(bridge=bridge,record=record,net=net,mode=mode,
                        mac_k50=mac0,mac_k200=S6.mac(pb[:len(z['fe_target']),j],z['fe_target'][:,j]),
                        ferr_k50_hz=ferr0,ferr_k200_hz=abs(fb[j]-z['fe_freq'][j]),
                        mac_ssi_k50=S6.mac(p0[sensors,j],field_ds['y_mode_shape_ssi'][:,j]),
                        mac_ssi_k200=S6.mac(pb[sensors,j],field_ds['y_mode_shape_ssi'][:,j]),
                        ferr_ssi_k50_hz=abs(f0[j]-field_ds['y_freq_hz'].reshape(-1)[j]),
                        ferr_ssi_k200_hz=abs(fb[j]-field_ds['y_freq_hz'].reshape(-1)[j])))
        print(f'bridge {bridge}: gate {gate:.2g}',flush=True)
    D.write_csv(OUT/'paired.csv',rows)
    D.write_csv(OUT/'field_b_convergence.csv',b_rows)
    D.write_csv(OUT/'field_c_convergence.csv',c_rows)
    D.write_csv(OUT/'input_checks.csv',checks)
    D.write_json(OUT/'gates.json',dict(decomp_max_abs_diff=gate,pass_gate=gate<1e-6,
        stored_input_max_abs_diff=max(r['stored_x_max_abs_diff'] for r in checks)))
    if gate>=1e-6: raise RuntimeError(f'decomposition gate failed: {gate}')
    print('done',len(rows),'gate',gate)

def summarize():
    import hashlib, json
    from collections import defaultdict
    rows=D.read_csv(OUT/'paired.csv'); b=D.read_csv(OUT/'field_b_convergence.csv')
    groups=defaultdict(list)
    for r in rows: groups[(r['bridge'],r['mode'])].append(r)
    out=[]
    for (bridge,mode),rr in sorted(groups.items()):
        out.append(dict(bridge=bridge,mode=mode,n=len(rr),
            delta_mac=float(np.mean([float(r['delta_mac']) for r in rr])),
            delta_ferr_hz=float(np.mean([float(r['delta_ferr_hz']) for r in rr])),
            relative_psd_l2=float(np.mean([float(r['relative_psd_l2']) for r in rr]))))
    D.write_csv(OUT/'bridge_mode_summary.csv',out)
    bc=[]
    for case,source,fields in (
        ('b',b,('mac_k50','mac_k200','ferr_k50_hz','ferr_k200_hz','mac_ssi_k50','mac_ssi_k200','ferr_ssi_k50_hz','ferr_ssi_k200_hz')),
        ('c',D.read_csv(OUT/'field_c_convergence.csv'),('mac_vs_ssi','mac_vs_fe','ferr_vs_ssi_hz'))):
        for mode in D.MODES:
            sub=[r for r in source if r['mode']==mode]
            if case=='b':
                bc.append(dict(case=case,mode=mode,n=len(sub),
                    delta_mac_fe=float(np.mean([float(r['mac_k200'])-float(r['mac_k50']) for r in sub])),
                    delta_mac_ssi=float(np.mean([float(r['mac_ssi_k200'])-float(r['mac_ssi_k50']) for r in sub])),
                    delta_ferr_fe_hz=float(np.mean([float(r['ferr_k200_hz'])-float(r['ferr_k50_hz']) for r in sub])),
                    delta_ferr_ssi_hz=float(np.mean([float(r['ferr_ssi_k200_hz'])-float(r['ferr_ssi_k50_hz']) for r in sub]))))
            else:
                by={(r['bridge'],r['net'],int(r['K'])):r for r in sub}
                pairs=[(by[(br,net,50)],by[(br,net,200)]) for br in D.C.LOOCV for net in NETS]
                bc.append(dict(case=case,mode=mode,n=len(pairs),
                    delta_mac_fe=float(np.mean([float(y['mac_vs_fe'])-float(x['mac_vs_fe']) for x,y in pairs])),
                    delta_mac_ssi=float(np.mean([float(y['mac_vs_ssi'])-float(x['mac_vs_ssi']) for x,y in pairs])),
                    delta_ferr_ssi_hz=float(np.mean([float(y['ferr_vs_ssi_hz'])-float(x['ferr_vs_ssi_hz']) for x,y in pairs]))))
    D.write_csv(OUT/'field_convergence_summary.csv',bc)
    (OUT/'.gitignore').write_text('paired.csv\nfield_b_convergence.csv\nfield_c_convergence.csv\ninput_checks.csv\n',encoding='utf-8')
    lines=['file\tbytes\tsha256']
    for name in ('paired.csv','field_b_convergence.csv','field_c_convergence.csv','input_checks.csv'):
        p=OUT/name; lines.append(f'{name}\t{p.stat().st_size}\t{hashlib.sha256(p.read_bytes()).hexdigest()}')
    (OUT/'LOCAL_TABLES.tsv').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    gate=json.loads((OUT/'gates.json').read_text())
    dm=float(np.mean([float(r['delta_mac']) for r in rows]))
    df=float(np.mean([float(r['delta_ferr_hz']) for r in rows]))
    dx=float(np.mean([float(r['relative_psd_l2']) for r in rows]))
    (OUT/'README.md').write_text('# EC-33 sampling-path control\n\n'
      'Nine generic-population FE bridge twins, three own records each, three main-network seeds. '
      'The 200 Hz path uses its original bandpass and Welch path. The field path resamples the raw '
      '200 Hz response to 128 Hz by polyphase 16/25, then applies the field builder bandpass, Welch, '
      'linear interpolation to the 400-bin training grid, row normalization and 50-step propagation. '
      'The reconstructed 200 Hz input is checked against, then scored from, its saved bit-identical case (b) input. '
      'Both paths use orientation edges and the generic FE target. Differences are field minus training.\n\n'
      f"Case (b) reproduction gate: maximum MAC/frequency difference {gate['decomp_max_abs_diff']:.3g}; pass < 1e-6: {gate['pass_gate']}. "
      f"Stored input maximum absolute difference {gate['stored_input_max_abs_diff']:.3g}. "
      f"Mean field-minus-training MAC {dm:+.6f}, frequency absolute-error change {df:+.6f} Hz; "
      f"mean relative node PSD L2 difference {dx:.6f}.\n\n"
      'See bridge_mode_summary.csv for bridge and mode means and paired.csv for all seed/record values. '
      'field_convergence_summary.csv gives K = 200 minus K = 50 changes for field cases (b) and (c) '
      'against the FE and SSI references. Local tables and checksums are in LOCAL_TABLES.tsv.\n',encoding='utf-8')

if __name__=='__main__':
    if '--summarize' in sys.argv: summarize()
    else: run()
