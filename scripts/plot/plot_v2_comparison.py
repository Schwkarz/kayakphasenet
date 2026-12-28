"""Paper comparison plots from final audited CSV only."""
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path('/mnt/kayak-lab/SLIP/kayak/paper/results/kayak_phase_v2_20260910_seed42')
with (ROOT/'main_results.csv').open() as f:rows=list(csv.DictReader(f))
with (ROOT/'paired_results.csv').open() as f:pairs=list(csv.DictReader(f))
english={'甲':'Liu','乙':'Chen','戊':'Mao','丙':'Hu','己':'Qian','丁':'Li'}
fig,axes=plt.subplots(1,2,figsize=(12,4))
x=np.arange(len(rows));means=np.array([float(r['macro_f1_mean']) for r in rows]);std=np.array([float(r['macro_f1_std']) for r in rows])
axes[0].bar(x,means,yerr=std,capsize=4,color=['#aaaaaa','#5278a8','#e39a44','#47946a'])
axes[0].set(xticks=x,xticklabels=[r['experiment'] for r in rows],ylim=(0,1),ylabel='Macro-F1',title='Six-athlete mean ± between-athlete SD (seed 42)')
for i,v in enumerate(means):axes[0].text(i,v+.015,f'{v:.3f}',ha='center',fontsize=9)
x=np.arange(len(pairs))
for exp,color in [('E0','#5278a8'),('E1','#e39a44'),('E2','#47946a')]:
    axes[1].plot(x,[float(r[exp]) for r in pairs],'o-',color=color,label=exp)
axes[1].set(xticks=x,xticklabels=[english[r['athlete']] for r in pairs],ylim=(0,1),ylabel='Held-out athlete Macro-F1',title='Identical test support; no athlete omitted');axes[1].legend()
for ax in axes:ax.grid(axis='y',alpha=.2)
fig.tight_layout()
for ext in ['png','pdf']:fig.savefig(ROOT/f'e0_e1_e2_comparison.{ext}',dpi=180)
plt.close(fig)
