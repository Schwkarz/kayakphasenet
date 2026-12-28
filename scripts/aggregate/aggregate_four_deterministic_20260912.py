#!/usr/bin/env python3
"""Aggregate four-athlete deterministic E1/E2 runs without hand-copied metrics."""
import argparse,csv,json,statistics
from collections import defaultdict
from pathlib import Path

ROOT=Path('/mnt/kayak-lab/SLIP/kayak')
def write(path,rows):
    keys=list(dict.fromkeys(k for r in rows for k in r));path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--schedules',type=Path,nargs='+',required=True);ap.add_argument('--output',type=Path,required=True);args=ap.parse_args()
    rows=[]
    for schedule in args.schedules:
        s=json.loads(schedule.read_text());assert s['status']=='completed'
        for x in s['completed']:
            run=ROOT/'runs'/x['run_id'];m=json.loads((run/'metrics.json').read_text());a=json.loads((run/'artifacts/audit.json').read_text());assert a['status']=='passed'
            rows.append(dict(run_id=m['run_id'],experiment=m['experiment'],seed=m['seed'],test_athlete=m['test_athlete'],macro_f1=m['macro_f1'],balanced_accuracy=m['balanced_accuracy'],accuracy=m['accuracy'],best_val_macro_f1=m['best_val_macro_f1'],support=m['support'],checkpoint=m['checkpoint']))
    experiment_seeds={e:sorted({r['seed'] for r in rows if r['experiment']==e}) for e in ['E1','E2']}
    expected={(e,s,p) for e in ['E1','E2'] for s in experiment_seeds[e] for p in ['甲','乙','丙','丁']}
    assert {(r['experiment'],r['seed'],r['test_athlete']) for r in rows}==expected
    by_seed=[]
    groups=defaultdict(list)
    for r in rows:groups[(r['experiment'],r['seed'])].append(r)
    for (e,s),v in sorted(groups.items()):
        by_seed.append(dict(experiment=e,seed=s,macro_f1_mean=statistics.mean(x['macro_f1'] for x in v),macro_f1_subject_sd=statistics.stdev(x['macro_f1'] for x in v),accuracy_mean=statistics.mean(x['accuracy'] for x in v),inner_val_macro_f1_mean=statistics.mean(x['best_val_macro_f1'] for x in v)))
    summary=[]
    for e in ['E1','E2']:
        v=[r for r in by_seed if r['experiment']==e];summary.append(dict(experiment=e,seeds=len(v),macro_f1_mean=statistics.mean(x['macro_f1_mean'] for x in v),macro_f1_seed_sd=statistics.stdev(x['macro_f1_mean'] for x in v) if len(v)>1 else '',accuracy_mean=statistics.mean(x['accuracy_mean'] for x in v),inner_val_macro_f1_mean=statistics.mean(x['inner_val_macro_f1_mean'] for x in v)))
    subject=[]
    for e in ['E1','E2']:
        for p in ['甲','乙','丙','丁']:
            v=[r for r in rows if r['experiment']==e and r['test_athlete']==p];subject.append(dict(experiment=e,test_athlete=p,seeds=len(v),macro_f1_mean=statistics.mean(x['macro_f1'] for x in v),macro_f1_seed_sd=statistics.stdev(x['macro_f1'] for x in v) if len(v)>1 else '',accuracy_mean=statistics.mean(x['accuracy'] for x in v)))
    sidx={(r['experiment'],r['test_athlete']):r for r in subject};paired=[]
    for p in ['甲','乙','丙','丁']:
        a=sidx[('E1',p)];b=sidx[('E2',p)];paired.append(dict(test_athlete=p,e1_macro_f1=a['macro_f1_mean'],e2_macro_f1_mean=b['macro_f1_mean'],e2_minus_e1=b['macro_f1_mean']-a['macro_f1_mean']))
    args.output.mkdir(parents=True,exist_ok=False);write(args.output/'per_run_results.csv',rows);write(args.output/'per_seed_results.csv',by_seed);write(args.output/'per_subject_results.csv',subject);write(args.output/'paired_e2_minus_e1.csv',paired);write(args.output/'main_results.csv',summary)
    payload=dict(status='completed',schedules=[str(x) for x in args.schedules],runs=len(rows),experiment_seeds=experiment_seeds,results=summary,paired=paired)
    (args.output/'summary.json').write_text(json.dumps(payload,ensure_ascii=False,indent=2)+'\n');print(json.dumps(payload,ensure_ascii=False))

if __name__=='__main__':main()
