from replay import OUT, ROOT
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt, font_manager
plt.rcParams.update({'font.family':font_manager.FontProperties(fname='/Library/Fonts/Arial Unicode.ttf').get_name(),'font.size':11,'axes.unicode_minus':False,'axes.spines.top':False,'axes.spines.right':False})
p=pd.read_csv(OUT/'evaluation.csv')
fig,axs=plt.subplots(3,1,figsize=(11,8.1))
fig.subplots_adjust(top=.84,left=.09,right=.975,bottom=.115,hspace=.56)
fig.suptitle('单桨划艇  |  每桨即时桨频与 NK 对比',fontsize=18,y=.977)
for ax,(w,a,b,title) in zip(axs,[('w1',1926,1966,'W1   旧版读数起伏较大，新版更接近 NK'),('w2',3598,3638,'W2   新版在 3604 秒偏高，随后偏低'),('w3',2648,2688,'W3   2668 秒的偏高有所减轻，仍与 NK 有差距')]):
    g=p[(p.watch==w)&p.watch_time_s.between(a,b)].set_index('watch_time_s').reindex(np.arange(a,b+1,2))
    for m,c,ls,l in [('v3_raw','#d97706','--','旧版逐桨原值'),('guard100_raw','#006caf','-','导数＋提前峰复核'),('nk_nearest_spm','#252525',':','NK 对照')]:
        ax.plot(g.index,g[m],ls,color=c,marker='o' if m.startswith('nk') else None,mfc='white',ms=4,lw=1.6,label=l)
    ax.set_title(title,loc='left',fontsize=12,pad=6);ax.set_ylabel('桨/分钟')
    ax.set_ylim(14,41);ax.set_xlim(a,b);ax.set_xticks(np.arange(a,b+1,4))
    ax.grid(alpha=.16)
fig.legend(*axs[0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.52,.937),ncol=3,frameon=False)
fig.text(.51,.052,'手表记录时间（秒）',ha='center')
fig.text(.09,.015,'2026.10.30 训练回放。每 2 秒取当时已发布的最新逐桨原值，空白表示缺值。三个片段用于展示改善与偏差。',fontsize=10)
fig.savefig(OUT/'comparison.png',dpi=155)
