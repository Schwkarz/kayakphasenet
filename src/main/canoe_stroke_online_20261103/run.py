"""Run the predeclared causal stroke prototype, then evaluate frozen outputs against NK."""
from pathlib import Path
import json, hashlib, sys, subprocess, time
import numpy as np
import pandas as pd
import scipy
from replay import replay, causal_filter, sample_availability, held_values, CONFIG

ROOT=Path(__file__).resolve().parents[3];BASE=ROOT/'runs/20261031_canoe_cadence_v1'
PREV=ROOT/'runs/20261103_canoe_window_comparison_v1'
RUN=ROOT/'runs/20261103_canoe_stroke_online_v1'

def js(path,value):path.write_text(json.dumps(value,ensure_ascii=False,indent=2))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    RUN.mkdir(exist_ok=False)
    for d in ['artifacts','predictions','figures/data']: (RUN/d).mkdir(parents=True)
    cfg=dict(CONFIG,run_id=RUN.name,date='2026-11-03',data='2026-10-30 W1/W2/W3',
        baselines=['causal12_same_filter_and_arrival_clock','offline12_centered_zero_phase'],
        evaluation='Frozen prior 1799 common eligible centers; nearest GPS-aligned NK <=2s. No event F1 without event labels.',
        clock='sample times reconstructed in packet intervals; publish at interpolation-right-support packet arrival',
        split='descriptive engineering replay, no fitting/training/test split',
        latency='peak-to-confirmation excludes filter phase and anatomical event offset; packet wait recorded separately')
    js(RUN/'config.yaml',cfg)
    (RUN/'command.txt').write_text('LD_LIBRARY_PATH=/mnt/kayak-lab/conda_envs/kayak/lib /mnt/kayak-lab/conda_envs/kayak/bin/python -u src/main/canoe_stroke_online_20261103/run.py\n')
    git=subprocess.run(['git','rev-parse','HEAD'],cwd=ROOT,capture_output=True,text=True)
    dirty=subprocess.run(['git','status','--short'],cwd=ROOT,capture_output=True,text=True)
    (RUN/'git_commit.txt').write_text(('NO_COMMIT\n' if git.returncode else git.stdout)+dirty.stdout)
    gpu=subprocess.run(['nvidia-smi'],capture_output=True,text=True)
    (RUN/'environment.txt').write_text(f'{sys.version}\nNumPy {np.__version__};SciPy {scipy.__version__};Pandas {pd.__version__}\nCPU float64; no random state or checkpoint\n'+gpu.stdout)
    files=[Path(__file__),Path(__file__).with_name('replay.py'),ROOT/'src/main/canoe_cadence_20261031/detect.py']
    for f in files:(RUN/'artifacts'/f.name).write_bytes(f.read_bytes())
    checks=[];runtime=[];all_comp=[];all_event_pairs=[];all_counts=[]
    # All predictions are produced before NK comparisons are calculated.
    for wid in ['w1','w2','w3']:
        d=np.load(BASE/wid/'imu.npz');g=d['gyro'];t=d['t'];packets=pd.read_csv(BASE/wid/'packets.csv')
        available=sample_availability(t,packets)
        started=time.perf_counter();events,updates,guides,filt=replay(g,available)
        elapsed=time.perf_counter()-started
        for name,frame in [('events',events),('updates',updates),('guides',guides)]:
            frame.to_csv(RUN/f'predictions/{wid}_{name}.csv',index=False)
        np.savez_compressed(RUN/f'artifacts/{wid}_causal.npz',t=t,gyro=filt,available_s=available)
        cut=30000
        prefix_events,prefix_updates,_,prefix_filter=replay(g[:cut],available[:cut])
        assert np.array_equal(prefix_filter,filt[:cut])
        for whole,part in [(events,prefix_events),(updates,prefix_updates)]:
            expected=whole[whole.confirmation_sample_s<cut/100].reset_index(drop=True)
            pd.testing.assert_frame_equal(expected,part.reset_index(drop=True),check_exact=True)
        assert (events.publish_s>=events.confirmation_sample_s-1e-9).all()
        assert (events.confirmation_sample_s>=events.peak_sample_s).all()
        checks.append(dict(watch=wid,prefix_filter_exact=True,prefix_events_exact=True,prefix_updates_exact=True,availability_valid=True))
        runtime.append(dict(watch=wid,recording_s=float(t[-1]),server_replay_wall_s=elapsed,
            accepted_intervals=int(len(updates)),candidate_events=int(len(events)),
            median_confirm_after_filtered_peak_s=float(events.loc[events.status=='stroke','confirm_after_peak_s'].median()),
            median_packet_wait_s=float(events.loc[events.status=='stroke','packet_wait_s'].median())))
        files.extend([BASE/wid/'imu.npz',BASE/wid/'packets.csv',PREV/f'predictions/{wid}_windows.csv',BASE/wid/'nk_gps_matched.csv',BASE/wid/'alignment_blocks.csv'])
        print(wid,'prediction done',runtime[-1],flush=True)
    # Compare on the same wall-clock query grid, with no retroactive backdating of predictions.
    for wid in ['w1','w2','w3']:
        p=pd.read_csv(PREV/f'predictions/{wid}_windows.csv');base=p[p.window_s==12].copy()
        q=base.watch_time_s.to_numpy()
        updates=pd.read_csv(RUN/f'predictions/{wid}_updates.csv');guides=pd.read_csv(RUN/f'predictions/{wid}_guides.csv')
        base.rename(columns={'imu_spm':'offline12'},inplace=True)
        base['stroke_raw']=held_values(updates,q,'raw_spm')
        base['stroke_median3']=held_values(updates,q,'display_spm')
        base['causal12']=held_values(guides,q,'spm',expiry_column=None,max_age=4)
        base['common_online_valid']=base[['stroke_raw','stroke_median3','causal12']].notna().all(axis=1)
        base['common_all_valid']=base[['stroke_raw','stroke_median3','causal12','offline12']].notna().all(axis=1)
        base.to_csv(RUN/f'predictions/{wid}_comparison.csv',index=False);all_comp.append(base)
        nk=pd.read_csv(BASE/wid/'nk_gps_matched.csv');blocks=pd.read_csv(BASE/wid/'alignment_blocks.csv')
        nk.to_csv(RUN/f'figures/data/{wid}_nk.csv',index=False)
        # Event-rate comparison at actual publication time; not an event matching score.
        ev=updates.copy();ev['watch']=wid;ev['nk_spm']=np.nan
        ev['active']=np.interp(ev.publish_s,q,base.speed_mps)>=1.5
        for i,r in ev[ev.active].iterrows():
            b=blocks[(blocks.gps_p90_m<=15)&(blocks.rows>=5)&(blocks.watch_start_s<=r.publish_s)&(blocks.watch_end_s>=r.publish_s)]
            if len(b)!=1:continue
            v=nk[nk.block==b.iloc[0].block]
            j=(v.watch_time_s-r.publish_s).abs().idxmin()
            if abs(nk.at[j,'watch_time_s']-r.publish_s)<=2:ev.at[i,'nk_spm']=nk.at[j,'nk_spm']
        ev.to_csv(RUN/f'predictions/{wid}_event_comparison.csv',index=False);all_event_pairs.append(ev)
        # Fixed 30s bins with continuous comparison eligibility. Counts are diagnostic.
        for start in np.arange(0,q.max()-30,30):
            sub=base[base.watch_time_s.ge(start)&base.watch_time_s.lt(start+30)]
            if len(sub)!=15 or not sub.eligible.all() or sub.block.nunique()!=1:continue
            block=sub.block.iloc[0]
            a=updates[(updates.peak_sample_s>=start)&(updates.peak_sample_s<start+30)]
            b=nk[(nk.block==block)&(nk.watch_time_s>=start)&(nk.watch_time_s<start+30)]
            all_counts.append(dict(watch=wid,start_s=start,end_s=start+30,imu_interval_events=len(a),nk_export_rows=len(b),difference=len(a)-len(b)))
    comp=pd.concat(all_comp);comp.to_csv(RUN/'predictions/comparison_all.csv',index=False)
    event_pairs=pd.concat(all_event_pairs);event_pairs.to_csv(RUN/'predictions/event_comparison_all.csv',index=False)
    pd.DataFrame(all_counts).to_csv(RUN/'predictions/counts_30s.csv',index=False)
    metrics=[]
    for wid in ['w1','w2','w3','pooled']:
        s=comp[comp.eligible] if wid=='pooled' else comp[(comp.watch==wid)&comp.eligible]
        for method in ['stroke_raw','stroke_median3','causal12','offline12']:
            v=s[s[method].notna()];e=v[method]-v.nk_nearest_spm
            common=s[s.common_all_valid];ce=common[method]-common.nk_nearest_spm
            metrics.append(dict(watch=wid,method=method,n_eligible=len(s),n_valid=len(v),
                coverage_pct=100*len(v)/len(s),mae_spm=e.abs().mean(),bias_spm=e.mean(),
                rmse_spm=np.sqrt((e**2).mean()),p95_abs_error_spm=e.abs().quantile(.95),
                usable_within2_pct=100*(e.abs()<=2).sum()/len(s),common_all_n=len(common),common_all_mae_spm=ce.abs().mean()))
    m=pd.DataFrame(metrics);m.to_csv(RUN/'metrics.csv',index=False)
    # A synthetic known cadence transition isolates algorithm behavior from NK clock uncertainty.
    t=np.arange(0,120,.01);truth=np.where(t<60,25.,40.);phase=2*np.pi*np.cumsum(truth/60)/100
    signal=np.sin(phase);signal[t>=100]=0
    g=np.column_stack([.4*signal,signal,.2*signal])
    se,su,sg,sy=replay(g)
    se.to_csv(RUN/'figures/data/synthetic_events.csv',index=False)
    su.to_csv(RUN/'figures/data/synthetic_updates.csv',index=False)
    test=pd.DataFrame(dict(time_s=t,true_spm=np.where(t<100,truth,0),
        raw=held_values(su,t,'raw_spm'),median3=held_values(su,t,'display_spm'),
        causal12=held_values(sg,t,'spm',expiry_column=None,max_age=4),input_y=g[:,1],filtered_y=sy[:,1]))
    test.to_csv(RUN/'figures/data/synthetic_curve.csv',index=False)
    synthetic={}
    for method in ['raw','median3','causal12']:
        good=test[(test.time_s>=60)&(test.time_s<100)].copy()
        hit=(abs(good[method]-40)<=2).to_numpy()
        # First full 5-second span within +/-5% after the known change.
        starts=np.flatnonzero(np.convolve(hit.astype(int),np.ones(500,dtype=int),mode='valid')==500)
        response=float(good.time_s.iloc[starts[0]]-60) if len(starts) else None
        after=test[test.time_s>=100];finite=after[after[method].notna()]
        synthetic[method]=dict(transition_25_to40_settle_5s_delay_s=response,
            last_finite_after_stop_s=float(finite.time_s.max()-100) if len(finite) else 0,
            stable25_mae=float((test.loc[test.time_s.between(30,55),method]-25).abs().mean()),
            stable40_mae=float((test.loc[test.time_s.between(80,95),method]-40).abs().mean()))
    js(RUN/'metrics.json',dict(results=metrics,runtime=runtime,synthetic=synthetic,checkpoint=None))
    js(RUN/'verification.json',dict(causality_checks=checks,evaluation_eligible_total=int(comp.eligible.sum()),
        no_event_ground_truth='No empirical missed/extra stroke precision or recall claimed'))
    js(RUN/'artifacts/source_input_hashes.json',{str(f.relative_to(ROOT)):sha(f) for f in files})
    (RUN/'summary.md').write_text('# 连续逐桨因果回放实验\n\n'+m.to_csv(index=False)+'\n\n'+json.dumps(synthetic,ensure_ascii=False,indent=2)+'\n')
    print(m.to_string(index=False),flush=True);print(json.dumps(synthetic),flush=True)

if __name__=='__main__':main()
