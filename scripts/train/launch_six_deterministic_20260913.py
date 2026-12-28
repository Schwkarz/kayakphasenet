#!/usr/bin/env python3
"""Resource-aware complete-six deterministic E1/E2 launcher with append-only registry."""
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

def is_registered(run_id):
    with (ROOT/'experiments/experiment_registry.csv').open(newline='') as f:return run_id in {r['run_id'] for r in csv.DictReader(f)}

def gpu_free():
    lines=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.free','--format=csv,noheader,nounits'],text=True).splitlines()
    return [int(line.split(',')[0]) for line in lines if int(line.split(',')[1])>=6000]

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--preflight',type=Path,required=True);ap.add_argument('--seeds',type=int,nargs='+');ap.add_argument('--experiments',choices=['E1','E2'],nargs='+',default=['E1','E2']);ap.add_argument('--device',choices=['cpu','cuda'],default='cuda');ap.add_argument('--max-workers',type=int,default=2);ap.add_argument('--resume-schedule',type=Path);args=ap.parse_args()
    pre=json.loads(args.preflight.read_text());assert pre['status']=='passed'
    if args.resume_schedule:
        schedule=args.resume_schedule;state=json.loads(schedule.read_text());stamp=state['stamp'];planned=state['planned']
        assert state['status'] in ['running','needs_attention'] and state['device']==args.device
        completed_keys={(x['experiment'],x['subject'],x['seed']) for x in state['completed']}
        for old in state.get('active',[]):
            key=(old['experiment'],old['subject'],old['seed']);out=ROOT/'runs'/old['run_id']
            if key in completed_keys:continue
            assert not Path(f"/proc/{old['pid']}").exists(),f"orphan child still running: {old['pid']}"
            log=ROOT/'experiments/logs'/f"{old['run_id']}.log"
            if not (out/'train.log').exists() and log.exists():shutil.copy2(log,out/'train.log')
            m=json.loads((out/'metrics.json').read_text());assert m['status']=='completed'
            if not (out/'artifacts/temporal_metrics.json').exists():
                with (out/'artifacts/temporal_metrics.log').open('x') as f:assert subprocess.run([str(PY),str(ROOT/'scripts/eval/temporal_segmentation_metrics_20260913.py'),'--run',str(out)],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT).returncode==0
            if not (out/'artifacts/audit.json').exists():
                with (out/'artifacts/audit.log').open('x') as f:assert subprocess.run([str(PY),str(ROOT/'scripts/eval/audit_six_deterministic_20260913.py'),'--run',str(out)],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT).returncode==0
            a=json.loads((out/'artifacts/audit.json').read_text());t=json.loads((out/'artifacts/temporal_metrics.json').read_text())
            assert m['status']=='completed' and a['status']=='passed' and t['version']=='kayak-temporal-metrics-v1-20260913'
            if not is_registered(old['run_id']):
                register(dict(run_id=old['run_id'],date=datetime.now(TZ).isoformat(),experiment=f"{old['experiment']}_six_deterministic",dataset='kayak_phase_v2_six_deterministic_20260913',
                    model='FrozenSLIP+Linear' if old['experiment']=='E1' else 'FrozenSLIP+TCN',seed=old['seed'],git_commit='NO_COMMIT',status='completed',
                    best_val_metric=m.get('best_val_macro_f1',''),test_metric=m.get('macro_f1',''),checkpoint=m.get('checkpoint',''),notes=f"Recovered after launcher interruption; complete six-person primary analysis; schedule={schedule.name}"))
            state['completed'].append(dict(experiment=old['experiment'],subject=old['subject'],slug=old['slug'],seed=old['seed'],run_id=old['run_id'],status='completed',
                exit_code=0,temporal_metrics_exit_code=0,audit_exit_code=0,macro_f1=m['macro_f1'],accuracy=m['accuracy'],elapsed_seconds=m['elapsed_seconds'],recovered_after_launcher_interruption=True))
            completed_keys.add(key)
        pending=deque(x for x in planned if (x['experiment'],x['subject'],x['seed']) not in completed_keys);active={}
        state.update(status='running',resumed_at=datetime.now(TZ).isoformat(),resume_count=state.get('resume_count',0)+1,max_workers=args.max_workers,active=[],not_started=list(pending));dump(schedule,state)
    else:
        assert args.seeds
        stamp=datetime.now(TZ).strftime('%Y%m%d_%H%M%S');schedule=ROOT/'experiments'/f'{stamp}_six_deterministic_e1e2_schedule.json'
        planned=[dict(experiment=e,subject=p,slug=s,seed=seed) for seed in args.seeds for e in args.experiments for p,s in PEOPLE]
        pending=deque(planned);active={};state=dict(status='running',stamp=stamp,created_at=datetime.now(TZ).isoformat(),preflight=str(args.preflight),device=args.device,max_workers=args.max_workers,planned=planned,completed=[],active=[],not_started=[])
        dump(schedule,state)
    print('SCHEDULE '+str(schedule),flush=True);(ROOT/'experiments/logs').mkdir(exist_ok=True)
    while pending or active:
        resources=list(range(args.max_workers)) if args.device=='cpu' else gpu_free()
        for gpu in resources:
            if not pending or gpu in active:continue
            job=pending.popleft();rid=f"{stamp}_v2six_det_{job['experiment'].lower()}_test{job['slug']}_seed{job['seed']}";out=ROOT/'runs'/rid;assert not out.exists()
            runner=ROOT/('src/main/e1_frozen_slip_linear/run_preconditioned_six.py' if job['experiment']=='E1' else 'src/main/e2_frozen_slip_tcn/run_six.py')
            log=ROOT/'experiments/logs'/f'{rid}.log';handle=log.open('x');cmd=[str(PY),str(runner),'--experiment',job['experiment'],'--test',job['subject'],'--seed',str(job['seed']),'--device',args.device,'--output',str(out)]
            env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=str(gpu) if args.device=='cuda' else '',KAYAK_EXEC_DEVICE=args.device,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',CUBLAS_WORKSPACE_CONFIG=':4096:8',PYTHONUNBUFFERED='1')
            proc=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=handle,stderr=subprocess.STDOUT)
            active[gpu]=dict(job=job,run_id=rid,out=out,log=log,handle=handle,proc=proc,gpu=gpu,cmd=cmd)
            print(json.dumps(dict(started=rid,resource=f'{args.device}:{gpu}',pid=proc.pid),ensure_ascii=False),flush=True)
        state['active']=[dict(**x['job'],run_id=x['run_id'],gpu=g,pid=x['proc'].pid) for g,x in active.items()];state['not_started']=list(pending);dump(schedule,state)
        for gpu,x in list(active.items()):
            code=x['proc'].poll()
            if code is None:continue
            x['handle'].close();x['out'].mkdir(exist_ok=True);shutil.copy2(x['log'],x['out']/'train.log')
            audit=None;temporal=None;metrics={}
            if (x['out']/'metrics.json').exists():metrics=json.loads((x['out']/'metrics.json').read_text())
            success=code==0 and metrics.get('status')=='completed'
            if success:
                with (x['out']/'artifacts/temporal_metrics.log').open('x') as f:temporal=subprocess.run([str(PY),str(ROOT/'scripts/eval/temporal_segmentation_metrics_20260913.py'),'--run',str(x['out'])],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT).returncode
                success=temporal==0
            if success:
                with (x['out']/'artifacts/audit.log').open('x') as f:audit=subprocess.run([str(PY),str(ROOT/'scripts/eval/audit_six_deterministic_20260913.py'),'--run',str(x['out'])],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT).returncode
                success=audit==0
            status='completed' if success else 'failed'
            if not (x['out']/'metrics.json').exists():dump(x['out']/'metrics.json',dict(status='failed',run_id=x['run_id'],exit_code=code))
            if not (x['out']/'summary.md').exists():(x['out']/'summary.md').write_text(f'# Failed\n\nExit {code}; audit {audit}; see train.log.\n')
            register(dict(run_id=x['run_id'],date=datetime.now(TZ).isoformat(),experiment=f"{x['job']['experiment']}_six_deterministic",
                dataset='kayak_phase_v2_six_deterministic_20260913',model='FrozenSLIP+Linear' if x['job']['experiment']=='E1' else 'FrozenSLIP+TCN',seed=x['job']['seed'],git_commit='NO_COMMIT',status=status,
                best_val_metric=metrics.get('best_val_macro_f1',''),test_metric=metrics.get('macro_f1',''),checkpoint=metrics.get('checkpoint',''),notes=f"Complete six-person primary analysis; eval attention dropout=0; temporal_metrics={temporal}; audit={audit}; schedule={schedule.name}"))
            entry=dict(**x['job'],run_id=x['run_id'],status=status,exit_code=code,temporal_metrics_exit_code=temporal,audit_exit_code=audit,macro_f1=metrics.get('macro_f1'),accuracy=metrics.get('accuracy'),elapsed_seconds=metrics.get('elapsed_seconds'))
            state['completed'].append(entry);del active[gpu];print(json.dumps(dict(completed=entry,progress=f"{len(state['completed'])}/{len(planned)}"),ensure_ascii=False),flush=True)
            if not success:
                state.update(status='needs_attention',active=[],not_started=list(pending));dump(schedule,state);return 1
        dump(schedule,state)
        if args.device=='cuda' and pending and not active:
            print(json.dumps(dict(waiting_for_gpu=True,free_required_mb=6000,remaining=len(pending)),ensure_ascii=False),flush=True)
        time.sleep(15)
    state.update(status='completed',finished_at=datetime.now(TZ).isoformat(),active=[],not_started=[]);dump(schedule,state);print('ALL_DONE '+str(schedule),flush=True)

if __name__=='__main__':sys.exit(main())
