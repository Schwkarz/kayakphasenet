#!/usr/bin/env python3
"""Plot the audited four-athlete deterministic E1/E2 comparison."""
import argparse,csv
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

def rows(path):
    with Path(path).open() as f:return list(csv.DictReader(f))

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--results',type=Path,required=True);args=ap.parse_args();out=args.results
    subject=rows(out/'per_subject_results.csv');people=['甲','乙','丙','丁'];labels=['Liu','Chen','Hu','Li'];x=np.arange(4);width=.36
    e1=[float(next(r for r in subject if r['experiment']=='E1' and r['test_athlete']==p)['macro_f1_mean']) for p in people]
    e2=[float(next(r for r in subject if r['experiment']=='E2' and r['test_athlete']==p)['macro_f1_mean']) for p in people]
    err=[float(next(r for r in subject if r['experiment']=='E2' and r['test_athlete']==p)['macro_f1_seed_sd']) for p in people]
    plt.figure(figsize=(6.2,3.8));plt.bar(x-width/2,e1,width,label='E1 Linear (deterministic)');plt.bar(x+width/2,e2,width,yerr=err,capsize=3,label='E2 TCN (3 seeds)')
    plt.xticks(x,labels);plt.ylabel('Macro-F1');plt.ylim(0,1);plt.xlabel('Held-out athlete');plt.legend(frameon=False);plt.tight_layout()
    plt.savefig(out/'four_athlete_e1_e2.png',dpi=220);plt.savefig(out/'four_athlete_e1_e2.pdf');plt.close()
    seed=rows(out/'per_seed_results.csv');e2s=[r for r in seed if r['experiment']=='E2'];xs=[int(r['seed']) for r in e2s];ys=[float(r['macro_f1_mean']) for r in e2s]
    plt.figure(figsize=(4.8,3.4));plt.plot(xs,ys,marker='o',label='E2 four-athlete mean');plt.axhline(np.mean(e1),color='tab:orange',linestyle='--',label='E1 deterministic mean')
    plt.xticks(xs);plt.ylim(0,1);plt.xlabel('Seed');plt.ylabel('Macro-F1');plt.legend(frameon=False);plt.tight_layout();plt.savefig(out/'e2_seed_stability.png',dpi=220);plt.savefig(out/'e2_seed_stability.pdf');plt.close()

if __name__=='__main__':main()
