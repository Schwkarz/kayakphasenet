"""Four-GPU bounded scheduler, complete logs, append-only experiment ledger."""
import argparse,csv,fcntl,json,os,shutil,subprocess,sys,time
from datetime import datetime,timedelta,timezone
from pathlib import Path
ROOT=Path('/mnt/kayak-lab/SLIP/kayak');TZ=timezone(timedelta(hours=8))
DIRS={'E0':'e0_tcn_cnn','E1':'e1_frozen_slip_linear','E2':'e2_frozen_slip_tcn'}
FIELDS=['run_id','date','experiment','dataset','model','seed','git_commit','status','best_val_metric','test_metric','checkpoint','notes']

def append(row):
    p=ROOT/'experiments/experiment_registry.csv'
    with p.open('a+',newline='') as f:
        fcntl.flock(f,fcntl.LOCK_EX);f.seek(0);old=list(csv.DictReader(f));assert row['run_id'] not in {r['run_id'] for r in old};f.seek(0,2)
        csv.DictWriter(f,fieldnames=FIELDS).writerow(row);f.flush();fcntl.flock(f,fcntl.LOCK_UN)

def main():
    a=argparse.ArgumentParser();a.add_argument('--smoke',action='store_true');a.add_argument('--experiment',nargs='+',default=['E0','E1','E2']);args=a.parse_args()
    stamp=datetime.now(TZ).strftime('%Y%m%d_%H%M%S');manifest=json.loads((ROOT/'data/manifests/kayak_phase_v2_zero_20260910/frozen_manifest.json').read_text())
    if not args.smoke:
        assert json.loads((ROOT/'experiments/zero_sync_preflight_20260910.json').read_text())['status']=='passed'
        assert any(json.loads(p.read_text()).get('status')=='smoke_completed' for p in (ROOT/'runs').glob('*v2_smoke*/metrics.json')), 'Smoke not passed'
    # Longest fits first minimizes tail; model budgets and subject order within each model unchanged.
    jobs=[('E0',manifest['sessions'][1])] if args.smoke else [(e,r) for e in ['E2','E0','E1'] if e in args.experiment for r in manifest['sessions']]
    group=ROOT/'experiments'/f'{stamp}_zero_sync_schedule.json'
    live={};done=[];specs=[];logroot=ROOT/'experiments/logs';logroot.mkdir(exist_ok=True)
    while jobs or live:
        for gpu in range(4):
            if gpu in live or not jobs:continue
            exp,row=jobs.pop(0);name=f'{stamp}_v2zero_{"smoke" if args.smoke else exp.lower()}_test{row["slug"]}_seed42';out=ROOT/'runs'/name
            assert not out.exists();cmd=[sys.executable,str(ROOT/'src/main'/DIRS[exp]/'run_zero.py'),'--experiment',exp,'--test',row['athlete_id'],'--output',str(out)]
            if args.smoke:cmd.append('--smoke')
            env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=str(gpu),OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',CUBLAS_WORKSPACE_CONFIG=':4096:8',PYTHONUNBUFFERED='1')
            log=logroot/(name+'.log');handle=log.open('w');p=subprocess.Popen(cmd,env=env,stdout=handle,stderr=subprocess.STDOUT,cwd=ROOT)
            rec=dict(run_id=name,output=str(out),experiment=exp,test=row['athlete_id'],gpu=gpu,log=str(log),command=cmd,pid=p.pid)
            specs.append(rec);live[gpu]=(p,handle,rec);print(json.dumps(dict(started=rec),ensure_ascii=False),flush=True)
        for gpu,(p,h,rec) in list(live.items()):
            rc=p.poll()
            if rc is None:continue
            h.close();out=Path(rec['output']);out.mkdir(exist_ok=True);shutil.copy2(rec['log'],out/'train.log')
            met=json.loads((out/'metrics.json').read_text()) if (out/'metrics.json').exists() else {}
            status=met.get('status','failed') if rc==0 else 'failed'
            if status=='failed' and not (out/'summary.md').exists():(out/'summary.md').write_text(f'# Failed\n\nProcess exit={rc}; see train.log.\n')
            append(dict(run_id=rec['run_id'],date=datetime.now(TZ).isoformat(),experiment='diagnostic_smoke_zero' if args.smoke else rec['experiment'],dataset=manifest['dataset_version'],model=rec['experiment'],seed=42,git_commit='NO_COMMIT',status=status,best_val_metric=met.get('best_val_macro_f1',''),test_metric='' if args.smoke else met.get('macro_f1',''),checkpoint=str(out/'checkpoints/last.pt') if (out/'checkpoints/last.pt').exists() else '',notes=f"gpu={gpu}; test={rec['test']}; exit={rc}; A-SYNC all-zero; {'same-subset diagnostic' if args.smoke else '6x5 nested LOSO'}"))
            done.append(dict(**rec,exit_code=rc,status=status));del live[gpu];print(json.dumps(done[-1],ensure_ascii=False),flush=True)
        group.write_text(json.dumps(dict(planned=specs,completed=done,remaining=len(jobs),active=[r[2] for r in live.values()]),ensure_ascii=False,indent=2))
        if live:time.sleep(2)
    print('SCHEDULE_DONE '+str(group),flush=True)
    return int(any(r['status']=='failed' for r in done))

if __name__=='__main__':sys.exit(main())
