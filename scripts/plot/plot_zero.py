"""Numerical-result-only plots, including the newly logged validation NLL."""
import argparse,csv,json,subprocess,sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path('/mnt/kayak-lab/SLIP/kayak')

def main():
    a=argparse.ArgumentParser();a.add_argument('run',type=Path);r=a.parse_args().run
    subprocess.run([sys.executable,str(ROOT/'scripts/plot/plot_v2.py'),str(r)],check=True)
    met=json.loads((r/'metrics.json').read_text())
    with (r/'metrics.csv').open() as f:rows=list(csv.DictReader(f))
    english={'甲':'Liu','乙':'Chen','戊':'Mao','丙':'Hu','己':'Qian','丁':'Li'}
    fig,ax=plt.subplots(figsize=(7,4));groups={}
    for row in rows:
        if row['stage']=='inner_validation':
            assert row['val_loss']!='' and np.isfinite(float(row['val_loss']))
            groups.setdefault(row['inner_val'],[]).append(row)
    for p,rs in groups.items():
        ax.plot([float(x['C'] if met['experiment']=='E1' else x['epoch']) for x in rs],[float(x['val_loss']) for x in rs],label=english[p])
    ax.set(xlabel='C (inverse regularization)' if met['experiment']=='E1' else 'Epoch',ylabel='Validation unweighted NLL',title=met['experiment']+' zero-sync validation loss')
    if met['experiment']=='E1':ax.set_xscale('log')
    ax.legend(fontsize=7);fig.tight_layout()
    for ext in ['png','pdf']:fig.savefig(r/'figures'/f'validation_loss.{ext}',dpi=160)
    plt.close(fig)

if __name__=='__main__':main()
