#!/usr/bin/env python3
"""CPU launcher for 24 new p=4/p=16 nested-LOSO outer runs."""
import argparse,csv,fcntl,json,os,shutil,subprocess,sys,time
from collections import deque
from datetime import datetime,timedelta,timezone
from pathlib import Path

ROOT=Path('/mnt/kayak-lab/SLIP/kayak');PY=Path('/mnt/kayak-lab/conda_envs/kayak/bin/python');TZ=timezone(timedelta(hours=8))
PEOPLE=[('甲','p01'),('乙','p02'),('丙','p03'),('丁','p04')]
FIELDS=['run_id','date','experiment','dataset','model','seed','git_commit','status','best_val_metric','test_metric','checkpoint','notes']

def dump(path,value):
    path=Path(path);tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n');tmp.replace(path)

def register(row):
    with (ROOT/'experiments/experiment_registry.csv').open('a+',newline='') as f:
        fcntl.flock(f,fcntl.LOCK_EX);f.seek(0);reader=csv.DictReader(f);assert reader.fieldnames==FIELDS
        assert row['run_id'] not in {r['run_id'] for r in reader};f.seek(0,2);csv.DictWriter(f,fieldnames=FIELDS).writerow(row);f.flush();fcntl.flock(f,fcntl.LOCK_UN)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--preflight',type=Path,required=True);ap.add_argument('--max-workers',type=int,default=12);args=ap.parse_args()
    pre=json.loads(args.preflight.read_text());assert pre['status']=='passed' and pre['execution_device']=='cpu'
    stamp=datetime.now(TZ).strftime('%Y%m%d_%H%M%S_%f');schedule=ROOT/'experiments'/f'{stamp}_four_patch_ablation_cpu_schedule.json'
    planned=[dict(patch_size=p,subject=n,slug=s,seed=seed) for p in [4,16] for seed in [42,43,44] for n,s in PEOPLE]
    pending=deque(planned);active={};state=dict(status='running',stamp=stamp,created_at=datetime.now(TZ).isoformat(),preflight=str(args.preflight),device='cpu',max_workers=args.max_workers,planned=planned,completed=[],active=[],not_started=[])
    dump(schedule,state);print('SCHEDULE '+str(schedule),flush=True);(ROOT/'experiments/logs').mkdir(exist_ok=True)
    while pending or active:
        for slot in range(args.max_workers):
            if not pending or slot in active:continue
            job=pending.popleft();rid=f"{stamp}_e2patch{job['patch_size']}_test{job['slug']}_seed{job['seed']}";out=ROOT/'runs'/rid;assert not out.exists()
            runner=ROOT/'src/main/e2_patch_ablation_20260914/run_patch.py';log=ROOT/'experiments/logs'/f'{rid}.log';handle=log.open('x')
            cmd=[str(PY),str(runner),'--experiment','E2','--test',job['subject'],'--seed',str(job['seed']),'--patch-size',str(job['patch_size']),'--device','cpu','--output',str(out)]
            env=os.environ.copy();env.update(KAYAK_PATCH_SIZE=str(job['patch_size']),CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',PYTHONUNBUFFERED='1')
            proc=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=handle,stderr=subprocess.STDOUT);active[slot]=dict(job=job,run_id=rid,out=out,log=log,handle=handle,proc=proc,cmd=cmd)
            print(json.dumps(dict(started=rid,resource=f'cpu:{slot}',pid=proc.pid),ensure_ascii=False),flush=True)
        state['active']=[dict(**x['job'],run_id=x['run_id'],slot=s,pid=x['proc'].pid) for s,x in active.items()];state['not_started']=list(pending);dump(schedule,state)
        for slot,x in list(active.items()):
            code=x['proc'].poll()
            if code is None:continue
            x['handle'].close();x['out'].mkdir(exist_ok=True);shutil.copy2(x['log'],x['out']/'train.log');metrics={};temporal=audit=None
            if (x['out']/'metrics.json').exists():metrics=json.loads((x['out']/'metrics.json').read_text())
            success=code==0 and metrics.get('status')=='completed'
            if success:
                with (x['out']/'artifacts/temporal_eval.log').open('x') as f:
                    temporal=subprocess.run([str(PY),str(ROOT/'scripts/eval/temporal_segmentation_metrics_20260913.py'),'--run',str(x['out'])],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT).returncode
                success=temporal==0
            if success:
                with (x['out']/'artifacts/audit.log').open('x') as f:
                    audit=subprocess.run([str(PY),str(ROOT/'scripts/eval/audit_patch_20260914.py'),'--run',str(x['out'])],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT).returncode
                success=audit==0
            status='completed' if success else 'failed'
            if not (x['out']/'metrics.json').exists():dump(x['out']/'metrics.json',dict(status='failed',run_id=x['run_id'],exit_code=code))
            if not (x['out']/'summary.md').exists():(x['out']/'summary.md').write_text(f'# Failed\n\nExit {code}; temporal {temporal}; audit {audit}; see train.log.\n')
            register(dict(run_id=x['run_id'],date=datetime.now(TZ).isoformat(),experiment=f"E2_PATCH_P{x['job']['patch_size']}",dataset='kayak_phase_v2_four_20260912',
                model='FrozenSLIP+capacity-matched-TCN',seed=x['job']['seed'],git_commit='NO_COMMIT',status=status,best_val_metric=metrics.get('best_val_macro_f1',''),test_metric=metrics.get('macro_f1',''),
                checkpoint=metrics.get('checkpoint',''),notes=f"theory-driven patch ablation; CPU; Mao/Qian excluded; audit={audit}; schedule={schedule.name}"))
            entry=dict(**x['job'],run_id=x['run_id'],status=status,exit_code=code,temporal_metrics_exit_code=temporal,audit_exit_code=audit,macro_f1=metrics.get('macro_f1'),micro_f1=metrics.get('micro_f1'),elapsed_seconds=metrics.get('elapsed_seconds'))
            state['completed'].append(entry);del active[slot];print(json.dumps(dict(completed=entry,progress=f"{len(state['completed'])}/{len(planned)}"),ensure_ascii=False),flush=True)
            if not success:
                state.update(status='needs_attention',active=[dict(run_id=z['run_id'],pid=z['proc'].pid) for z in active.values()],not_started=list(pending));dump(schedule,state);return 1
        dump(schedule,state);time.sleep(2)
    state.update(status='completed',finished_at=datetime.now(TZ).isoformat(),active=[],not_started=[]);dump(schedule,state);print('ALL_DONE '+str(schedule),flush=True)

if __name__=='__main__':sys.exit(main())
