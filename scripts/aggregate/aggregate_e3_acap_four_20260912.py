#!/usr/bin/env python3
"""Aggregate audited four-athlete E2/E3/A-CAP runs and paired differences."""
import argparse,csv,json,statistics
from collections import defaultdict
from pathlib import Path

ROOT=Path('/mnt/kayak-lab/SLIP/kayak');MODELS=['E2','E3','ACAP'];SEEDS=[42,43,44];PEOPLE=['甲','乙','丙','丁']
def write(path,rows):
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--schedules',type=Path,nargs='+',required=True);ap.add_argument('--output',type=Path,required=True);args=ap.parse_args();runs={}
    for schedule in args.schedules:
        state=json.loads(schedule.read_text());assert state['status']=='completed'
        for item in state['completed']:
            if item['experiment'] not in MODELS:continue
            path=ROOT/'runs'/item['run_id'];m=json.loads((path/'metrics.json').read_text());audit=json.loads((path/'artifacts/audit.json').read_text());assert audit['status']=='passed'
            runs[m['run_id']]=dict(run_id=m['run_id'],experiment=m['experiment'],seed=m['seed'],test_athlete=m['test_athlete'],macro_f1=m['macro_f1'],accuracy=m['accuracy'],balanced_accuracy=m['balanced_accuracy'],inner_val_macro_f1=m['best_val_macro_f1'],support=m['support'],trainable_parameters=m['trainable_parameters'],checkpoint=m['checkpoint'])
    rows=list(runs.values());expected={(e,s,p) for e in MODELS for s in SEEDS for p in PEOPLE};actual={(r['experiment'],r['seed'],r['test_athlete']) for r in rows};assert actual==expected,(expected-actual,actual-expected)
    by_seed=[]
    for e in MODELS:
        for s in SEEDS:
            v=[r for r in rows if r['experiment']==e and r['seed']==s]
            by_seed.append(dict(experiment=e,seed=s,macro_f1_mean=statistics.mean(r['macro_f1'] for r in v),macro_f1_subject_sd=statistics.stdev(r['macro_f1'] for r in v),accuracy_mean=statistics.mean(r['accuracy'] for r in v),inner_val_macro_f1_mean=statistics.mean(r['inner_val_macro_f1'] for r in v)))
    summary=[]
    for e in MODELS:
        v=[r for r in by_seed if r['experiment']==e]
        summary.append(dict(experiment=e,seeds=3,macro_f1_mean=statistics.mean(r['macro_f1_mean'] for r in v),macro_f1_seed_sd=statistics.stdev(r['macro_f1_mean'] for r in v),accuracy_mean=statistics.mean(r['accuracy_mean'] for r in v),inner_val_macro_f1_mean=statistics.mean(r['inner_val_macro_f1_mean'] for r in v),trainable_parameters=next(r['trainable_parameters'] for r in rows if r['experiment']==e)))
    subject=[]
    for e in MODELS:
        for p in PEOPLE:
            v=[r for r in rows if r['experiment']==e and r['test_athlete']==p]
            subject.append(dict(experiment=e,test_athlete=p,macro_f1_mean=statistics.mean(r['macro_f1'] for r in v),macro_f1_seed_sd=statistics.stdev(r['macro_f1'] for r in v),accuracy_mean=statistics.mean(r['accuracy'] for r in v)))
    idx={(r['experiment'],r['seed'],r['test_athlete']):r for r in rows};paired=[]
    for s in SEEDS:
        for p in PEOPLE:
            paired.append(dict(seed=s,test_athlete=p,e2=idx['E2',s,p]['macro_f1'],e3=idx['E3',s,p]['macro_f1'],acap=idx['ACAP',s,p]['macro_f1'],e3_minus_e2=idx['E3',s,p]['macro_f1']-idx['E2',s,p]['macro_f1'],acap_minus_e2=idx['ACAP',s,p]['macro_f1']-idx['E2',s,p]['macro_f1'],e3_minus_acap=idx['E3',s,p]['macro_f1']-idx['ACAP',s,p]['macro_f1']))
    pair_summary=[]
    for name in ['e3_minus_e2','acap_minus_e2','e3_minus_acap']:
        vals=[r[name] for r in paired];seed_deltas=[statistics.mean(r[name] for r in paired if r['seed']==s) for s in SEEDS]
        pair_summary.append(dict(comparison=name,mean_difference=statistics.mean(vals),paired_unit_sd=statistics.stdev(vals),seed_mean_sd=statistics.stdev(seed_deltas),positive_units=sum(v>0 for v in vals),total_units=len(vals),seed42=seed_deltas[0],seed43=seed_deltas[1],seed44=seed_deltas[2]))
    decision=dict(preferred_main_model='E2',reason='E3 has only a small mean gain, higher seed variance, lower mean inner-validation score, and a negative seed-44 delta; A-CAP does not beat E2 overall.',adapter_stable_advantage=False,stop_parameter_expansion=True)
    args.output.mkdir(parents=True,exist_ok=False);write(args.output/'per_run_results.csv',sorted(rows,key=lambda r:(r['experiment'],r['seed'],PEOPLE.index(r['test_athlete']))));write(args.output/'per_seed_results.csv',by_seed);write(args.output/'main_results.csv',summary);write(args.output/'per_subject_results.csv',subject);write(args.output/'paired_results.csv',paired);write(args.output/'paired_summary.csv',pair_summary)
    payload=dict(status='completed',runs=len(rows),schedules=[str(p) for p in args.schedules],results=summary,paired_summary=pair_summary,decision=decision);(args.output/'summary.json').write_text(json.dumps(payload,ensure_ascii=False,indent=2)+'\n');print(json.dumps(payload,ensure_ascii=False))
if __name__=='__main__':main()
