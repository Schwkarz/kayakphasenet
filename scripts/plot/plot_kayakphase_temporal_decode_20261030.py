"""Plot saved source candidate metrics only; never load subject data or train."""
import argparse,csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--run',type=Path,required=True);a=ap.parse_args()
    with (a.run/'figures/data/source_candidates.csv').open() as f:rows=list(csv.DictReader(f))
    values=[100*float(r['mean_macro_f1']) for r in rows];names=[r['candidate'] for r in rows]
    fig,ax=plt.subplots(figsize=(10,4));ax.bar(names,values,color=['#536878']+['#348ABD']*9)
    ax.axhline(values[0],color='#cc3333',linestyle='--',label='Unchanged original model')
    ax.set_ylabel('Source three-person mean Macro-F1 (%)');ax.set_xlabel('Fixed temporal postprocessor')
    ax.set_ylim(max(0,min(values)-3),max(values)+2);ax.tick_params(axis='x',rotation=35);ax.legend()
    fig.tight_layout()
    for ext in ['png','pdf','svg']:fig.savefig(a.run/'figures'/('source_candidates.'+ext),dpi=180)
