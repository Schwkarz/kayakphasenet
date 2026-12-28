#!/usr/bin/env python3
"""Single-worker CPU launcher for curated-four E0 nested LOSO."""
import argparse,csv,fcntl,json,os,shutil,subprocess,sys,time
from collections import deque
from datetime import datetime,timedelta,timezone
from pathlib import Path

ROOT=Path('/mnt/kayak-lab/SLIP/kayak');PY=Path('/mnt/kayak-lab/conda_envs/kayak/bin/python');TZ=timezone(timedelta(hours=8));PEOPLE=[('甲','p01'),('乙','p02'),('丙','p03'),('丁','p04')]
FIELDS=['run_id','date','experiment','dataset','model','seed','git_commit','status','best_val_metric','test_metric','checkpoint','notes']
def dump(path,value):
    path=Path(path);tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n');tmp.replace(path)
def register(row):
    with (ROOT/'experiments/experiment_registry.csv').open('a+',newline='') as f:
        fcntl.flock(f,fcntl.LOCK_EX);f.seek(0);reader=csv.DictReader(f);assert reader.fieldnames==FIELDS;assert row['run_id'] not in {r['run_id'] for r in reader}
        f.seek(0,2);csv.DictWriter(f,fieldnames=FIELDS).writerow(row);f.flush();fcntl.flock(f,fcntl.LOCK_UN)
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--seed',type=int,required=True);args=ap.parse_args();assert args.seed in [42,43,44]
    stamp=datetime.now(TZ).strftime('%Y%m%d_%H%M%S_%f')+f'_seed{args.seed}';schedule=ROOT/'experiments'/f'{stamp}_four_gold_e0_schedule.json'
    planned=[dict(experiment='E0',subject=p,slug=s,seed=args.seed) for p,s in PEOPLE];pending=deque(planned);active=None
    state=dict(status='running',stamp=stamp,created_at=datetime.now(TZ).isoformat(),device='cpu',max_workers=1,planned=planned,completed=[],active=[],not_started=[]);dump(schedule,state);print('SCHEDULE '+str(schedule),flush=True)
    while pending or active:
        if active is None and pending:
            job=pending.popleft();rid=f"{stamp}_v2four_gold_e0_test{job['slug']}_seed{job['seed']}";out=ROOT/'runs'/rid;assert not out.exists();log=ROOT/'experiments/logs'/f'{rid}.log';handle=log.open('x')
            cmd=[str(PY),str(ROOT/'src/main/e2_frozen_slip_tcn/run_four.py'),'--experiment','E0','--test',job['subject'],'--seed',str(job['seed']),'--device','cpu','--output',str(out)]
            env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',PYTHONUNBUFFERED='1')
            proc=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=handle,stderr=subprocess.STDOUT);active=dict(job=job,run_id=rid,out=out,log=log,handle=handle,proc=proc)
            print(json.dumps(dict(started=rid,pid=proc.pid),ensure_ascii=False),flush=True)
        state['active']=[] if active is None else [dict(**active['job'],run_id=active['run_id'],pid=active['proc'].pid)];state['not_started']=list(pending);dump(schedule,state)
        if active is not None and active['proc'].poll() is not None:
            x=active;code=x['proc'].returncode;x['handle'].close();x['out'].mkdir(exist_ok=True);shutil.copy2(x['log'],x['out']/'train.log');m=json.loads((x['out']/'metrics.json').read_text()) if (x['out']/'metrics.json').exists() else {};temporal=audit=None
            success=code==0 and m.get('status')=='completed' and m.get('experiment')=='E0'
            if success:
                with (x['out']/'artifacts/temporal_metrics.log').open('x') as f:temporal=subprocess.run([str(PY),str(ROOT/'scripts/eval/temporal_segmentation_metrics_20260913.py'),'--run',str(x['out'])],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT).returncode
                success=temporal==0
            if success:
                with (x['out']/'artifacts/audit.log').open('x') as f:audit=subprocess.run([str(PY),str(ROOT/'scripts/eval/audit_e0_four_gold_20260913.py'),'--run',str(x['out'])],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT).returncode
                success=audit==0
            status='completed' if success else 'failed';assert success,(code,temporal,audit)
            register(dict(run_id=x['run_id'],date=datetime.now(TZ).isoformat(),experiment='E0_four_gold_nested',dataset=m['dataset'],model='RawIMU+TCN',seed=args.seed,git_commit='NO_COMMIT',status=status,
                best_val_metric=m['best_val_macro_f1'],test_metric=m['macro_f1'],checkpoint=m['checkpoint'],notes=f'Curated gold-standard primary; temporal_metrics=0; audit=0; schedule={schedule.name}'))
            entry=dict(**x['job'],run_id=x['run_id'],status=status,exit_code=code,temporal_metrics_exit_code=temporal,audit_exit_code=audit,macro_f1=m['macro_f1'],accuracy=m['accuracy'],elapsed_seconds=m['elapsed_seconds'])
            state['completed'].append(entry);active=None;print(json.dumps(dict(completed=entry,progress=f"{len(state['completed'])}/4"),ensure_ascii=False),flush=True)
        dump(schedule,state);time.sleep(10)
    state.update(status='completed',finished_at=datetime.now(TZ).isoformat(),active=[],not_started=[]);dump(schedule,state);print('ALL_DONE '+str(schedule),flush=True)
if __name__=='__main__':sys.exit(main())
