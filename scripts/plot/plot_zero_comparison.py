"""Plot paired zero-offset ablation and cross-label results from saved CSV only."""
import argparse,csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def rows(p):
    with p.open() as f:return list(csv.DictReader(f))

def main():
    ap=argparse.ArgumentParser();ap.add_argument('results',type=Path);d=ap.parse_args().results
    tab=rows(d/'ablation.csv');pairs=rows(d/'paired_results.csv');cross=rows(d/'cross_evaluation_summary.csv')
    models=['E0','E1','E2'];tab={r['experiment']:r for r in tab}
    fig,axes=plt.subplots(1,2,figsize=(12,4));x=np.arange(3);w=.34
    for shift,key,label,color in [(-w/2,'main_common_macro_f1','Main clock','#4C78A8'),(w/2,'zero_common_macro_f1','Zero clock','#F58518')]:
        means=[float(tab[e][key+'_mean']) for e in models];std=[float(tab[e][key+'_std']) for e in models]
        axes[0].bar(x+shift,means,w,yerr=std,capsize=4,label=label,color=color)
        for i,value in enumerate(means):axes[0].text(i+shift,value+.018,f'{value:.3f}',ha='center',fontsize=8,bbox=dict(facecolor='white',edgecolor='none',alpha=.9,pad=1),zorder=6)
    axes[0].set(xticks=x,xticklabels=models,ylim=(0,1),ylabel='Macro-F1',title='Own labels, common raw samples (seed 42)');axes[0].legend(fontsize=8)
    people=['甲','乙','戊','丙','己','丁'];english=['Liu','Chen','Mao','Hu','Qian','Li']
    for exp in models:
        lookup={r['athlete']:float(r['zero_minus_main_common']) for r in pairs if r['experiment']==exp}
        axes[1].plot(np.arange(6),[lookup[p] for p in people],'.-',label=exp)
    axes[1].axhline(0,color='black',lw=.8);axes[1].set(xticks=range(6),xticklabels=english,ylabel='Macro-F1 difference: zero minus main',title='Paired athlete differences');axes[1].legend(fontsize=8)
    fig.suptitle('Full nested retraining; bars show between-athlete SD, not multi-seed uncertainty',fontsize=10)
    fig.tight_layout()
    for ext in ['png','pdf']:fig.savefig(d/f'zero_sync_comparison.{ext}',dpi=180)
    plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(10,3.7));lookup={r['experiment']:r for r in cross}
    for ax,e in zip(axes,models):
        r=lookup[e];a=np.array([[float(r['main_model_main_labels_mean']),float(r['main_model_zero_labels_mean'])],
            [float(r['zero_model_main_labels_mean']),float(r['zero_model_zero_labels_mean'])]])
        im=ax.imshow(a,vmin=0,vmax=1,cmap='Blues')
        for i in range(2):
            for j in range(2):ax.text(j,i,f'{a[i,j]:.4f}',ha='center',va='center',color='white' if a[i,j]>.6 else 'black')
        ax.set(title=e,xticks=[0,1],yticks=[0,1],xticklabels=['Main labels','Zero labels'],yticklabels=['Main model','Zero model'])
    fig.suptitle('Cross-evaluation: six-athlete mean Macro-F1 on identical raw observations',fontsize=10)
    fig.subplots_adjust(left=.09,right=.89,bottom=.15,top=.86,wspace=.6);cb=fig.add_axes([.92,.2,.015,.58]);fig.colorbar(im,cax=cb,label='Macro-F1')
    for ext in ['png','pdf']:fig.savefig(d/f'cross_label_comparison.{ext}',dpi=180,bbox_inches='tight',pad_inches=.15)
    plt.close(fig)

if __name__=='__main__':main()
