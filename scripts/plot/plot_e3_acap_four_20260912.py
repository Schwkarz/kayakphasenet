#!/usr/bin/env python3
"""Plot four-athlete E2/E3/A-CAP means and seed stability."""
import argparse,csv
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
def read(path):
    with Path(path).open() as f:return list(csv.DictReader(f))
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--results',type=Path,required=True);args=ap.parse_args();out=args.results
    main=read(out/'main_results.csv');labels=['E2','E3 Adapter','A-CAP'];keys=['E2','E3','ACAP'];means=[float(next(r for r in main if r['experiment']==k)['macro_f1_mean']) for k in keys];errs=[float(next(r for r in main if r['experiment']==k)['macro_f1_seed_sd']) for k in keys]
    plt.figure(figsize=(5.2,3.6));x=np.arange(3);plt.bar(x,means,yerr=errs,capsize=4);plt.xticks(x,labels);plt.ylim(0,1);plt.ylabel('Macro-F1');plt.xlabel('Model');plt.tight_layout();plt.savefig(out/'model_comparison.png',dpi=220);plt.savefig(out/'model_comparison.pdf');plt.close()
    seed=read(out/'per_seed_results.csv');plt.figure(figsize=(5.2,3.6))
    for k,label,marker in zip(keys,labels,['o','s','^']):
        v=[r for r in seed if r['experiment']==k];plt.plot([int(r['seed']) for r in v],[float(r['macro_f1_mean']) for r in v],marker=marker,label=label)
    plt.xticks([42,43,44]);plt.ylim(0,1);plt.xlabel('Seed');plt.ylabel('Macro-F1');plt.legend(frameon=False);plt.tight_layout();plt.savefig(out/'seed_stability.png',dpi=220);plt.savefig(out/'seed_stability.pdf');plt.close()
    subject=read(out/'per_subject_results.csv');people=['甲','乙','丙','丁'];plabel=['Liu','Chen','Hu','Li'];x=np.arange(4);width=.25;plt.figure(figsize=(6.4,3.8))
    for i,(k,label) in enumerate(zip(keys,labels)):
        v=[next(r for r in subject if r['experiment']==k and r['test_athlete']==p) for p in people];plt.bar(x+(i-1)*width,[float(r['macro_f1_mean']) for r in v],width,yerr=[float(r['macro_f1_seed_sd']) for r in v],capsize=2,label=label)
    plt.xticks(x,plabel);plt.ylim(0,1);plt.xlabel('Held-out athlete');plt.ylabel('Macro-F1');plt.legend(frameon=False,ncol=3);plt.tight_layout();plt.savefig(out/'per_subject_comparison.png',dpi=220);plt.savefig(out/'per_subject_comparison.pdf');plt.close()
if __name__=='__main__':main()
