"""Plot only saved numerical artifacts; never invokes model inference or training."""
import argparse,csv,json,shutil
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def main():
    p=argparse.ArgumentParser();p.add_argument('run',type=Path);a=p.parse_args();r=a.run
    m=json.loads((r/'metrics.json').read_text());figdir=r/'figures';figdir.mkdir(exist_ok=True)
    with (r/'metrics.csv').open() as handle:c=list(csv.DictReader(handle))
    shutil.copy2(r/'metrics.csv',figdir/'data/training_curve.csv')
    fig,ax=plt.subplots(figsize=(7,4))
    english={'甲':'Liu','乙':'Chen','戊':'Mao','丙':'Hu','己':'Qian','丁':'Li'}
    groups={}
    for row in c:
        if row['stage'] in ['inner_validation','same_subset_overfit'] and row.get('macro_f1'):
            groups.setdefault(row['inner_val'],[]).append(row)
    for name,rows in groups.items():
        ax.plot([float(v['C'] if m.get('experiment')=='E1' else v['epoch']) for v in rows],[float(v['macro_f1']) for v in rows],'.-',label=english.get(name,str(name)))
    ax.set(xlabel='Epoch / LBFGS iteration',ylabel='Validation Macro-F1',title=m.get('experiment','Smoke')+' validation')
    if m.get('experiment')=='E1':ax.set_xscale('log');ax.set_xlabel('C (inverse regularization)')
    if ax.lines:ax.legend(fontsize=7)
    fig.tight_layout()
    for ext in ['png','pdf']:fig.savefig(figdir/f'validation_curve.{ext}',dpi=160)
    plt.close(fig)
    if m.get('experiment')!='E1':
        fig,ax=plt.subplots(figsize=(7,4))
        groups={}
        for row in c:
            if row.get('train_loss'):groups.setdefault((row['stage'],row['inner_val']),[]).append(row)
        for name,rows in groups.items():
            ax.plot([float(v['epoch']) for v in rows],[float(v['train_loss']) for v in rows],label=str(name[0])+' '+english.get(name[1],str(name[1])))
        ax.set(xlabel='Epoch within fit',ylabel='Mean training cross-entropy',title='Training losses (separate inner/refit trajectories)');ax.legend(fontsize=6);fig.tight_layout()
        for ext in ['png','pdf']:fig.savefig(figdir/f'training_loss.{ext}',dpi=160)
        plt.close(fig)
    if 'confusion_matrix' not in m:return
    cm=np.asarray(m['confusion_matrix']);fig,ax=plt.subplots(figsize=(5,4));im=ax.imshow(cm,cmap='Blues')
    for i in range(4):
        for j in range(4):ax.text(j,i,str(cm[i,j]),ha='center',va='center',color='white' if cm[i,j]>cm.max()/2 else 'black')
    ax.set(xticks=range(4),yticks=range(4),xticklabels=['Catch','Drive','Release','Recovery'],yticklabels=['Catch','Drive','Release','Recovery'],xlabel='Predicted phase',ylabel='Annotated phase',title=m['experiment']+' raw counts')
    fig.colorbar(im,ax=ax,label='Samples');fig.tight_layout()
    for ext in ['png','pdf']:fig.savefig(figdir/f'confusion_matrix.{ext}',dpi=160)
    plt.close(fig)
    with np.load(r/'predictions/test_predictions.npz') as z:
        t=(z['timestamp_ms'][:3].ravel()-z['timestamp_ms'][0,0])/1000;y=z['labels'][:3].ravel();pr=z['predictions'][:3].ravel()
    with (figdir/'data/first_three_windows.csv').open('w',newline='') as handle:
        writer=csv.writer(handle);writer.writerow(['time_seconds','ground_truth','prediction']);writer.writerows(zip(t,y,pr))
    fig,ax=plt.subplots(figsize=(10,3));ax.step(t,np.where(y<0,np.nan,y),where='post',label='Annotation');ax.step(t,pr,where='post',alpha=.7,label='Prediction')
    ax.set(xlabel='Seconds from first evaluated window',ylabel='Phase ID (model 0–3)',yticks=range(4),title='First three evaluated windows (fixed selection)');ax.legend();fig.tight_layout()
    for ext in ['png','pdf']:fig.savefig(figdir/f'first_three_windows.{ext}',dpi=160)
    plt.close(fig)

if __name__=='__main__':main()
