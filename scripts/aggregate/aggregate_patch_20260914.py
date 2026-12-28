#!/usr/bin/env python3
"""Aggregate p=4/8/16 capacity-matched E2 runs; p=8 is reused, not retrained."""
import argparse,csv,itertools,json
from collections import defaultdict
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

ROOT=Path('/mnt/kayak-lab/SLIP/kayak');PEOPLE=['甲','乙','丙','丁'];SEEDS=[42,43,44]

def write_csv(path,rows):
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)

def sign_flip(values):
    x=np.asarray(values,float);obs=abs(x.mean());null=[abs(np.mean(x*np.asarray(s))) for s in itertools.product([-1.,1.],repeat=len(x))]
    return float(np.mean(np.asarray(null)>=obs-1e-15))

def from_run(run,patch,seed,person,source):
    m=json.loads((run/'metrics.json').read_text());t=json.loads((run/'artifacts/temporal_metrics.json').read_text())
    assert m['status']=='completed' and int(m['seed'])==seed and m['test_athlete']==person
    micro=float(t['point'].get('micro_f1',m['accuracy']));assert abs(micro-m['accuracy'])<1e-12
    return dict(patch_size=patch,seed=seed,test_athlete=person,run_id=run.name,source=source,macro_f1=m['macro_f1'],micro_f1=micro,
        balanced_accuracy=m['balanced_accuracy'],segmental_f1_at_25=t['segmental']['f1_at_25']['f1'],edit_score=t['edit_score'],
        boundary_f1_at_200ms=t['boundary']['at_200ms']['f1'],boundary_mae_at_200ms=t['boundary']['at_200ms']['matched_mae_ms'],
        trainable_parameters=m['trainable_parameters'],frozen_parameters=m['frozen_parameters'],inner_val_macro_f1=m['best_val_macro_f1'])

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--schedule',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);args=ap.parse_args();assert not args.output.exists()
    schedule=json.loads(args.schedule.read_text());assert schedule['status']=='completed' and len(schedule['completed'])==24
    rows=[]
    for x in schedule['completed']:
        assert x['status']=='completed' and x['exit_code']==x['temporal_metrics_exit_code']==x['audit_exit_code']==0
        rows.append(from_run(ROOT/'runs'/x['run_id'],int(x['patch_size']),int(x['seed']),x['subject'],'new_cpu_nested_loso'))
    p8=list(csv.DictReader((ROOT/'paper/results/20260914_four_gold_primary_v3_microf1/per_run_results.csv').open()))
    for x in p8:
        if x['experiment']=='E2':rows.append(from_run(ROOT/'runs'/x['run_id'],8,int(x['seed']),x['test_athlete'],'reused_audited_stage017'))
    assert len(rows)==36 and {(r['patch_size'],r['seed'],r['test_athlete']) for r in rows}==set(itertools.product([4,8,16],SEEDS,PEOPLE))
    assert {r['trainable_parameters'] for r in rows}=={1778436} and {r['frozen_parameters'] for r in rows}=={116044800}
    groups=defaultdict(list)
    for r in rows:groups[(r['patch_size'],r['seed'])].append(r)
    per_seed=[]
    keys=['macro_f1','micro_f1','balanced_accuracy','segmental_f1_at_25','edit_score','boundary_f1_at_200ms','boundary_mae_at_200ms','inner_val_macro_f1']
    for p in [4,8,16]:
        for seed in SEEDS:
            q=groups[(p,seed)];assert {r['test_athlete'] for r in q}==set(PEOPLE)
            per_seed.append(dict(patch_size=p,seed=seed,subjects=4,**{k:float(np.mean([r[k] for r in q])) for k in keys}))
    main=[]
    for p in [4,8,16]:
        q=[r for r in per_seed if r['patch_size']==p]
        main.append(dict(patch_size=p,token_count=400//p,seeds=3,subjects=4,macro_f1_mean=float(np.mean([r['macro_f1'] for r in q])),macro_f1_seed_sd=float(np.std([r['macro_f1'] for r in q],ddof=1)),
            micro_f1_mean=float(np.mean([r['micro_f1'] for r in q])),micro_f1_seed_sd=float(np.std([r['micro_f1'] for r in q],ddof=1)),
            segmental_f1_at_25_mean=float(np.mean([r['segmental_f1_at_25'] for r in q])),boundary_f1_at_200ms_mean=float(np.mean([r['boundary_f1_at_200ms'] for r in q])),
            boundary_mae_at_200ms_mean=float(np.mean([r['boundary_mae_at_200ms'] for r in q])),trainable_parameters=1778436,frozen_parameters=116044800))
    index={(r['patch_size'],r['seed'],r['test_athlete']):r for r in rows};paired=[];tests={}
    for p in [4,16]:
        athlete=[]
        for person in PEOPLE:
            q=[]
            for seed in SEEDS:
                a=index[(p,seed,person)];b=index[(8,seed,person)]
                q.append(a['macro_f1']-b['macro_f1']);paired.append(dict(patch_size=p,seed=seed,test_athlete=person,macro_f1=a['macro_f1'],p8_macro_f1=b['macro_f1'],difference=a['macro_f1']-b['macro_f1']))
            athlete.append(dict(test_athlete=person,difference=float(np.mean(q))))
        d=[x['difference'] for x in athlete];tests[str(p)]=dict(mean_difference=float(np.mean(d)),positive_athletes=sum(v>0 for v in d),athletes=4,exact_sign_flip_p=sign_flip(d),per_subject={x['test_athlete']:x['difference'] for x in athlete})
    args.output.mkdir(parents=True);write_csv(args.output/'per_run_results.csv',rows);write_csv(args.output/'per_seed_results.csv',per_seed);write_csv(args.output/'main_results.csv',main);write_csv(args.output/'paired_vs_p8.csv',paired)
    summary=dict(status='completed',scope='four-person gold cohort',protocol='strict nested LOSO, three paired seeds',schedule=str(args.schedule),runs=36,new_runs=24,reused_p8_runs=12,
        capacity_match='exact: 1,778,436 trainable parameters for every patch size',results=main,paired_vs_p8=tests,inference_unit='athlete; seeds averaged within athlete')
    (args.output/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
    x=np.arange(3);means=[r['macro_f1_mean'] for r in main];sd=[r['macro_f1_seed_sd'] for r in main]
    fig,ax=plt.subplots(figsize=(5.3,3.8));ax.errorbar(x,means,yerr=sd,fmt='o-',capsize=4);ax.set_xticks(x,['p=4\n40 ms','p=8\n80 ms','p=16\n160 ms']);ax.set_ylabel('Macro-F1');ax.set_title('Gold cohort: patch-resolution ablation');ax.grid(axis='y',alpha=.25);fig.tight_layout();fig.savefig(args.output/'patch_ablation.png',dpi=180);fig.savefig(args.output/'patch_ablation.pdf');plt.close(fig)
    print(json.dumps(summary,ensure_ascii=False))

if __name__=='__main__':main()
