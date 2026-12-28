#!/usr/bin/env python3
"""Single-worker CPU launcher for complete-six A-PRETRAIN paired seeds."""
import argparse,csv,fcntl,json,os,shutil,subprocess,sys,time
from collections import deque
from datetime import datetime,timedelta,timezone
from pathlib import Path

ROOT=Path('/mnt/kayak-lab/SLIP/kayak');PY=Path('/mnt/kayak-lab/conda_envs/kayak/bin/python');TZ=timezone(timedelta(hours=8))
PEOPLE=[('甲','p01'),('乙','p02'),('戊','p05'),('丙','p03'),('己','p06'),('丁','p04')]
FIELDS=['run_id','date','experiment','dataset','model','seed','git_commit','status','best_val_metric','test_metric','checkpoint','notes']

def dump(path,value):
    path=Path(path);tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n');tmp.replace(path)

def register(row):
    with (ROOT/'experiments/experiment_registry.csv').open('a+',newline='') as f:
        fcntl.flock(f,fcntl.LOCK_EX);f.seek(0);reader=csv.DictReader(f);assert reader.fieldnames==FIELDS
        assert row['run_id'] not in {r['run_id'] for r in reader};f.seek(0,2);csv.DictWriter(f,fieldnames=FIELDS).writerow(row);f.flush();fcntl.flock(f,fcntl.LOCK_UN)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--preflight',type=Path,required=True);ap.add_argument('--seeds',type=int,nargs='+',required=True)
    ap.add_argument('--subjects',nargs='+',choices=[p for p,_ in PEOPLE]);args=ap.parse_args();selected=PEOPLE if args.subjects is None else [x for x in PEOPLE if x[0] in args.subjects]
    pre=json.loads(args.preflight.read_text());assert pre['status']=='passed' and pre['objective'].startswith('A-PRETRAIN')
    stamp=datetime.now(TZ).strftime('%Y%m%d_%H%M%S_%f')+f"_seed{'-'.join(map(str,args.seeds))}";schedule=ROOT/'experiments'/f'{stamp}_six_apretrain_schedule.json'
    planned=[dict(experiment='APRETRAIN',subject=p,slug=s,seed=seed) for seed in args.seeds for p,s in selected]
    pending=deque(planned);active=None
    state=dict(status='running',stamp=stamp,created_at=datetime.now(TZ).isoformat(),preflight=str(args.preflight),device='cpu',max_workers=1,planned=planned,completed=[],active=[],not_started=[])
    dump(schedule,state);print('SCHEDULE '+str(schedule),flush=True);(ROOT/'experiments/logs').mkdir(exist_ok=True)
    while pending or active:
        if active is None and pending:
            job=pending.popleft();rid=f"{stamp}_v2six_randomfrozen_test{job['slug']}_seed{job['seed']}";out=ROOT/'runs'/rid;assert not out.exists()
            runner=ROOT/'src/main/e2_frozen_slip_tcn/run_apretrain_six.py';log=ROOT/'experiments/logs'/f'{rid}.log';handle=log.open('x')
            cmd=[str(PY),str(runner),'--experiment','APRETRAIN','--test',job['subject'],'--seed',str(job['seed']),'--device','cpu','--output',str(out)]
            env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES='',KAYAK_EXEC_DEVICE='cpu',KAYAK_RANDOM_ENCODER_SEED=str(job['seed']),OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',PYTHONUNBUFFERED='1')
            proc=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=handle,stderr=subprocess.STDOUT);active=dict(job=job,run_id=rid,out=out,log=log,handle=handle,proc=proc,cmd=cmd)
            print(json.dumps(dict(started=rid,resource='cpu:0',pid=proc.pid),ensure_ascii=False),flush=True)
        state['active']=[] if active is None else [dict(**active['job'],run_id=active['run_id'],pid=active['proc'].pid)];state['not_started']=list(pending);dump(schedule,state)
        if active is not None and active['proc'].poll() is not None:
            x=active;code=x['proc'].returncode;x['handle'].close();x['out'].mkdir(exist_ok=True);shutil.copy2(x['log'],x['out']/'train.log')
            metrics=json.loads((x['out']/'metrics.json').read_text()) if (x['out']/'metrics.json').exists() else {};temporal=audit=None
            success=code==0 and metrics.get('status')=='completed' and metrics.get('experiment')=='APRETRAIN'
            if success:
                with (x['out']/'artifacts/temporal_metrics.log').open('x') as f:temporal=subprocess.run([str(PY),str(ROOT/'scripts/eval/temporal_segmentation_metrics_20260913.py'),'--run',str(x['out'])],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT).returncode
                success=temporal==0
            if success:
                with (x['out']/'artifacts/audit.log').open('x') as f:audit=subprocess.run([str(PY),str(ROOT/'scripts/eval/audit_apretrain_six_20260913.py'),'--run',str(x['out'])],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT).returncode
                success=audit==0
            status='completed' if success else 'failed'
            if not (x['out']/'metrics.json').exists():dump(x['out']/'metrics.json',dict(status='failed',run_id=x['run_id'],exit_code=code))
            if not (x['out']/'summary.md').exists():(x['out']/'summary.md').write_text(f'# Failed\n\nExit {code}; temporal {temporal}; audit {audit}; see train.log.\n')
            register(dict(run_id=x['run_id'],date=datetime.now(TZ).isoformat(),experiment='APRETRAIN_six_random_frozen',dataset='kayak_phase_v2_six_random_frozen_20260913',
                model='RandomFrozenSLIP+TCN',seed=x['job']['seed'],git_commit='NO_COMMIT',status=status,best_val_metric=metrics.get('best_val_macro_f1',''),
                test_metric=metrics.get('macro_f1',''),checkpoint=metrics.get('checkpoint',''),notes=f"Paired E2 causal control; temporal_metrics={temporal}; audit={audit}; schedule={schedule.name}"))
            entry=dict(**x['job'],run_id=x['run_id'],status=status,exit_code=code,temporal_metrics_exit_code=temporal,audit_exit_code=audit,
                macro_f1=metrics.get('macro_f1'),accuracy=metrics.get('accuracy'),elapsed_seconds=metrics.get('elapsed_seconds'))
            state['completed'].append(entry);active=None;print(json.dumps(dict(completed=entry,progress=f"{len(state['completed'])}/{len(planned)}"),ensure_ascii=False),flush=True)
            if not success:state.update(status='needs_attention',active=[],not_started=list(pending));dump(schedule,state);return 1
        dump(schedule,state);time.sleep(10)
    state.update(status='completed',finished_at=datetime.now(TZ).isoformat(),active=[],not_started=[]);dump(schedule,state);print('ALL_DONE '+str(schedule),flush=True);return 0

if __name__=='__main__':sys.exit(main())
