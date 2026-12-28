"""Figures for the C1 online IMU replay report, from saved event streams."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use("Agg")
from matplotlib import font_manager as fm, pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter

root = Path(__file__).resolve().parents[2]
data = root/'runs/canoe_fusion_realtime_v1'
font = '/Library/Fonts/Arial Unicode.ttf'
fm.fontManager.addfont(font)
mpl.rcParams.update({'font.family':fm.FontProperties(fname=font).get_name(),
                     'font.size':13,'axes.unicode_minus':False,'axes.spines.top':False,
                     'axes.spines.right':False,'axes.edgecolor':'#76838b',
                     'xtick.major.size':0,'ytick.major.size':0,'axes.axisbelow':True,
                     'lines.solid_capstyle':'round'})
ink,blue,red,teal,orange,violet='#111111','#1765AA','#AC2020','#007D78','#C0600A','#774FA2'
modes=['base','phase','litegyro','light','guarded']
names=['A   角速度基线','B   六轴融合','C   轻量角速度','D   轻量六轴融合','E   轻量融合 + 谐波复核']
colors=[blue,orange,teal,violet,'#007A54']

def save(f,name):
    f.savefig(data/(name+'.png'),dpi=180,facecolor='white')
    plt.close(f)

def summary():
    m=pd.read_csv(data/'metrics.csv')
    r=pd.read_csv(data/'runtime.csv').groupby('mode').mean(numeric_only=True)
    s=m[m.group=='all'].set_index('method')
    e=pd.read_csv(data/'event_rates.csv')
    e=e[e.group=='all'].set_index('method')
    rows=[]
    for mode in modes:
        k=mode+'_raw'
        rows.append([s.loc[k,'mape'],s.loc[mode+'_display','mape'],e.loc[k,'mape'],
                     int(e.loc[k,'emitted']),s.loc[k,'coverage'],r.loc[mode,'cpu_ms_100_samples']])
    f=plt.figure(figsize=(12.6,6.0))
    def label(x,y,s,sz=13,**kw):
        f.text(x,y,s,fontsize=sz,ha=kw.pop('ha','center'),va='center',**kw)
    label(.5,.941,'五种方法的桨频误差与计算开销',20,weight='bold')
    xx=[.035,.355,.47,.594,.705,.809,.928]
    for i,title in enumerate(['方案','原值误差','平滑误差','发布时误差','输出次数','覆盖率','CPU 毫秒']):
        label(xx[i],.824,title,14,weight='bold',ha='left' if i==0 else 'center')
    for j,(name,row,color) in enumerate(zip(names,rows,colors)):
        y=.731-j*.109
        f.add_artist(Line2D([.021,.021],[y-.026,y+.026],color=color,lw=4))
        label(xx[0],y,name,13.6,ha='left')
        for k,v in enumerate(row):
            if k<3:
                left=xx[k+1]-.047
                f.add_artist(mpl.patches.Rectangle((left,y-.029),.094*v/7,.058,
                    transform=f.transFigure,facecolor=color,alpha=.13,linewidth=0))
            z=f'{v:.2f}%' if k in (0,1,2,4) else f'{v:,}' if k==3 else f'{v:.2f}'
            label(xx[k+1],y,z,14,weight='bold' if k==0 else 'normal')
        f.add_artist(Line2D([.014,.984],[y+.055]*2,color=ink if j==0 else '#D0D9DC',lw=1))
    f.add_artist(Line2D([.014,.984],[.238]*2,color=ink,lw=1))
    label(.02,.172,'原值与平滑值按固定时刻对比 NK，覆盖率为 1,799 个时刻中有读数的比例。发布时误差按每次输出匹配 NK。',12.6,ha='left')
    label(.02,.100,'误差均为平均绝对百分比误差，越低越好。CPU 耗时按电脑回放每 100 个样本计算，取三块表的均值。',12.6,ha='left')
    save(f,'comparison')

def examples():
    table=pd.read_csv(data/'evaluation.csv')
    f,axes=plt.subplots(2,1,figsize=(12.6,8.2))
    f.subplots_adjust(left=.088,right=.975,bottom=.104,top=.835,hspace=.56)
    f.text(.5,.955,'同一条加速度复核规则，为什么有时反而偏高？',fontsize=20,
           ha='center',weight='bold')
    for i,(watch,lo,hi,focus,ttl) in enumerate([
        ('w2',3432,3456,3444,'W2   提前峰被替换，连续两次大幅跳动减小'),
        ('w3',3626,3650,3638,'W3   前一峰被推迟，下一桨的间隔偏短')]):
        ax=axes[i]
        t=table[(table.watch==watch)&table.watch_time_s.between(lo,hi)]
        ax.axvspan(focus-.8,focus+.8,facecolor='#F4ECDD',zorder=0)
        for mode,col,style,width,lab in [('base',blue,'-',3.7,'A  角速度基线'),('phase',orange,'--',2.4,'B  六轴融合')]:
            df=pd.read_csv(data/f'{watch}_{mode}.csv')
            sel=df[(df.publish_s>=lo-5)&(df.publish_s<=hi+4)]
            assert (sel.kind=='stroke').all()
            ax.step(sel.publish_s,sel.raw_spm,where='post',color=col,ls=style,lw=width,label=lab)
        ax.plot(t.watch_time_s,t.nk_nearest_spm,color=ink,lw=1.6,marker='o',ms=5,label='NK  参考值')
        row=t[t.watch_time_s==focus].iloc[0]
        ax.set_title(ttl,loc='left',fontsize=15,pad=10,weight='bold')
        ax.set_title(f'{focus} 秒    NK {row.nk_nearest_spm:.1f}    A {row.base_raw:.1f}    B {row.phase_raw:.1f}',
                     loc='right',fontsize=13.3,pad=10)
        ax.set(xlim=(lo,hi),ylim=(15,42),xticks=range(lo,hi+1,2),yticks=[15,20,25,30,35,40],ylabel='桨/分钟')
        ax.grid(axis='y',color='#E0E5E7')
        ax.xaxis.set_major_formatter(FormatStrFormatter('%d'))
    axes[-1].set_xlabel('手表记录时间（秒）',labelpad=7)
    h,l=axes[0].get_legend_handles_labels()
    f.legend(h,l,ncol=3,loc='upper center',bbox_to_anchor=(.5,.948),frameon=False,handlelength=3)
    save(f,'cases')

def step():
    df=pd.read_csv(data/'synthetic_step.csv')
    f,ax=plt.subplots(figsize=(12.6,4.9))
    f.subplots_adjust(left=.083,right=.975,bottom=.172,top=.737)
    f.text(.5,.90,'模拟提频后，轻量算法能否一直保持 40 桨/分钟？',fontsize=20,ha='center',weight='bold')
    ax.axvline(77.99,ls=':',color='#626B70',lw=1.4)
    for mode,lab,color,ls,w in [('light','C、D  轻量版',violet,'-',4.2),
                               ('guarded','A、B、E  输出重合',teal,'--',3.0)]:
        s=df[df['mode']==mode]
        xs=s.confirm_s.to_numpy()
        ys=s.raw_spm.to_numpy()
        ax.step(np.r_[xs,110],np.r_[ys,ys[-1]],where='post',color=color,ls=ls,lw=w,label=lab)
    ax.step([50,60,110],[25,40,40],where='post',color=ink,ls=':',lw=2,label='模拟目标')
    ax.set(xlim=(50,110),ylim=(16,44),xticks=range(50,111,5),yticks=[20,25,30,35,40],
           ylabel='桨/分钟',xlabel='模拟时间（秒）')
    ax.grid(axis='y',color='#E0E5E7')
    ax.text(82,31,'约 78 秒，C、D 选中两倍周期',fontsize=14)
    ax.text(82,27,'约 80 秒，读数降到 20 桨/分钟',fontsize=14)
    f.legend(loc='upper center',bbox_to_anchor=(.5,.87),ncol=3,frameon=False,handlelength=3)
    save(f,'step')

if __name__=='__main__':
    summary()
    examples()
    step()
