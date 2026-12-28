"""Figures and report from saved audited results only; no model inference."""
from pathlib import Path
import argparse,csv,json,hashlib
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path('/mnt/kayak-lab/SLIP/kayak')
PHASES=['entry_catch','pull_drive','exit_release','recovery']
EN=['Entry','Pull','Exit','Recovery']
CN=['入水','拉桨','出水','回桨']

def load(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write_csv(p,rows):
    with p.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def save(fig,p):
    for ext in ['png','pdf','svg']:fig.savefig(str(p)+'.'+ext,dpi=180,bbox_inches='tight')
    plt.close(fig)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--experiment',type=Path,required=True);args=ap.parse_args()
    exp=args.experiment;s=load(exp/'summary.json');audit=load(exp/'audit.json');assert audit['status']=='passed'
    dest=ROOT/'paper/results/20261028_kayakphase_acs_warmup_strict';dest.mkdir(parents=True,exist_ok=False)
    figs=dest/'figures';(figs/'data').mkdir(parents=True)
    records={a:load(ROOT/'runs'/name/'metrics.json') for a,name in s['runs'].items()}
    sup,new=records['supervised'],records['ssl'];old=load(ROOT/'runs'/s['protocol']['historical_ssl_run']/'metrics.json')
    compare=[('supervised',sup),('previous_ssl',old),('warmup_strict_ssl',new)]
    labels=['Supervised','Previous SSL','Warmup + strict SSL'];colors=['#526D8B','#CF8B5A','#0D9488']
    rows=[{'method':method,'run_id':r['run_id'],'macro_f1':r['macro_f1'],'balanced_accuracy':r['balanced_accuracy'],
           'f1_at_25':r['temporal']['segmental']['f1_at_25']['f1'],'final_epochs':r['outer_refit_epochs'],
           'final_optimizer_steps':r['optimizer_steps']} for method,r in compare]
    write_csv(dest/'main_results.csv',rows)
    (dest/'audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2)+'\n')
    write_csv(figs/'data/per_phase_metrics.csv',[{'method':method,'phase':p,**r['per_class'][p]} for method,r in compare for p in PHASES])
    curves=[]
    for arm,r in records.items():
        with (ROOT/'runs'/r['run_id']/'metrics.csv').open(encoding='utf-8-sig') as f:
            curves.extend({'arm':arm,**x} for x in csv.DictReader(f))
    write_csv(figs/'data/training_curves.csv',curves)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(1,2,figsize=(12,4.5))
    for i,(method,r) in enumerate(compare):
        bars=axes[0].bar(np.arange(2)+(i-1)*.25,[r['macro_f1']*100,r['temporal']['segmental']['f1_at_25']['f1']],.24,label=labels[i],color=colors[i])
        axes[0].bar_label(bars,fmt='%.1f',fontsize=8,padding=2)
        axes[1].bar(np.arange(4)+(i-1)*.25,[r['per_class'][p]['f1']*100 for p in PHASES],.24,label=labels[i],color=colors[i])
    axes[0].set_xticks(range(2),['Macro-F1','Segment F1@25']);axes[1].set_xticks(range(4),EN)
    for a in axes:a.set_ylim(0,105);a.set_ylabel('Score (%)');a.legend(fontsize=8);a.grid(axis='y',alpha=.2);a.set_axisbelow(True)
    fig.suptitle('KayakPhaseNet | August only | Liu held out | 25% labels | seed 42 | 252 final updates')
    fig.tight_layout();save(fig,figs/'comparison')
    outer=[x for x in curves if x['arm']=='ssl' and x['stage']=='outer_refit']
    write_csv(figs/'data/warmup_threshold_acceptance.csv',outer)
    fig,axes=plt.subplots(1,3,figsize=(12,3.7));epoch=[int(x['epoch']) for x in outer]
    axes[0].plot(epoch,[float(x['unsupervised_weight_mean']) for x in outer],marker='o',color=colors[2]);axes[0].set_ylabel('Mean unsupervised weight')
    for p,name in zip(PHASES,EN):axes[1].plot(epoch,[float(x['threshold_'+p]) for x in outer],label=name)
    axes[1].set_ylabel('Confidence threshold');axes[1].set_ylim(.85,1.01);axes[1].legend(fontsize=8)
    axes[2].plot(epoch,[100*float(x['pseudo_acceptance']) if int(x['unlabeled_points_considered']) else np.nan for x in outer],marker='o',color=colors[2]);axes[2].set_ylabel('Pseudo-label acceptance (%)');axes[2].set_ylim(0,100)
    for a in axes:a.set_xlabel('Epoch');a.axvspan(.5,2.5,color='#CBD5E1',alpha=.35);a.grid(alpha=.2)
    axes[0].set_title('Warmup (shaded), then ramp');axes[1].set_title('All classes: at least 0.90');axes[2].set_title('Warmup: no pseudo-labels used')
    fig.tight_layout();save(fig,figs/'training_schedule')
    preds={method:dict(np.load(ROOT/'runs'/r['run_id']/'predictions/test_predictions.npz')) for method,r in compare}
    d=preds['supervised'];seconds=(d['timestamps_ms'].reshape(-1)-d['timestamps_ms'].reshape(-1)[0])/1000;keep=seconds<12
    timeline=[{'seconds':float(seconds[i]),'truth':int(d['y_true'].reshape(-1)[i]),**{method:int(preds[method]['y_pred'].reshape(-1)[i]) for method,r in compare}} for i in np.flatnonzero(keep)]
    write_csv(figs/'data/prediction_first12_seconds.csv',timeline)
    fig,axes=plt.subplots(4,1,figsize=(12,7),sharex=True)
    for a,name,values,col in zip(axes,['Ground truth']+labels,[d['y_true']]+[preds[m]['y_pred'] for m,r in compare],['#343E4B']+colors):
        a.step(seconds[keep],values.reshape(-1)[keep],where='post',color=col);a.set_yticks(range(4),EN);a.set_ylabel(name,fontsize=9);a.grid(alpha=.2)
    axes[-1].set_xlabel('Seconds from first scoring window');fig.tight_layout();save(fig,figs/'prediction_timeline')
    fig,axes=plt.subplots(1,3,figsize=(12,3.7))
    for a,val in zip(axes,['乙','丙','丁']):
        for arm,col in [('supervised',colors[0]),('ssl',colors[2])]:
            rr=[x for x in curves if x['arm']==arm and x['inner_val']==val]
            a.plot([int(x['epoch']) for x in rr],[float(x['val_macro_f1']) for x in rr],label=arm,color=col)
        a.set_title('Source validation: '+{'乙':'Chen','丙':'Hu','丁':'Li'}[val]);a.set_xlabel('Epoch');a.set_ylabel('Macro-F1');a.legend();a.grid(alpha=.2)
    fig.tight_layout();save(fig,figs/'source_validation')
    for arm,r in records.items():
        out=ROOT/'runs'/r['run_id'];cm=np.asarray(r['confusion_matrix']);fig,a=plt.subplots(figsize=(5,4))
        im=a.imshow(cm,cmap='Blues')
        for (i,j),v in np.ndenumerate(cm):a.text(j,i,str(v),ha='center',va='center',color='white' if v>cm.max()*.5 else 'black')
        a.set_xticks(range(4),EN);a.set_yticks(range(4),EN);a.set_xlabel('Predicted phase');a.set_ylabel('True phase');a.set_title(arm+' | Liu test counts');fig.colorbar(im,ax=a);fig.tight_layout();save(fig,out/'figures/confusion_matrix')
    delta=100*(new['macro_f1']-sup['macro_f1']);old_delta=100*(new['macro_f1']-old['macro_f1'])
    active=[x for x in outer if int(x['unlabeled_points_considered'])];accepted=sum(int(x['unlabeled_points_accepted']) for x in active);considered=sum(int(x['unlabeled_points_considered']) for x in active)
    diag={'warmup_epochs':2,'ramp_epochs':3,'active_pseudo_acceptance':accepted/considered,'accepted_points':accepted,'considered_points':considered,
          'delta_vs_supervised_pp':delta,'delta_vs_previous_ssl_pp':old_delta,'supervised_repeat_exact':True}
    (dest/'training_diagnostics.json').write_text(json.dumps(diag,ensure_ascii=False,indent=2)+'\n')
    lines=['# KayakPhaseNet：监督预热＋严格伪标签小测试','',f'**新半监督Macro-F1 {new["macro_f1"]:.2%}，相对纯监督变化{delta:+.2f}个百分点，相对上次半监督变化{old_delta:+.2f}个百分点。**','',
           '甲留出，乙/丙/丁训练；只用八月，每人开放25%训练标签。最终两组均7轮、252次更新，预热包含在总预算内；纯监督重跑的模型参数和全部测试概率与上一轮逐元素一致。','',
           '## 这次改了什么','', '前2轮只学真实标签；第3–5轮逐步增加无标签损失；第6–7轮使用完整权重。所有类别置信度至少90%才接纳，阈值初值90%、EMA从0.999改为0.99。SLIP冻结、TCN结构、数据、增强及优化器沿用上轮。','',
           '| 方法 | Macro-F1 | 段级F1@25 |','|---|---:|---:|']
    for name,r in [('纯监督',sup),('上次半监督',old),('本次预热＋严格筛选',new)]:lines.append(f'| {name} | {r["macro_f1"]:.2%} | {r["temporal"]["segmental"]["f1_at_25"]["f1"]:.2f} |')
    lines+=['','![总体与四相位](figures/comparison.png)','','| 相位 | 纯监督F1 | 上次半监督F1 | 本次半监督F1 |','|---|---:|---:|---:|']
    for p,name in zip(PHASES,CN):lines.append(f'| {name} | {sup["per_class"][p]["f1"]:.2%} | {old["per_class"][p]["f1"]:.2%} | {new["per_class"][p]["f1"]:.2%} |')
    lines+=['','## 预热和筛选有没有生效','',f'前2轮没有使用无标签数据，两组参数每轮完全一致。之后5轮伪标签总接纳率为{accepted/considered:.2%}；接纳率表示筛选比例，不表示正确率。', '',
            '![预热权重、门槛与接纳率](figures/training_schedule.png)','','![相同12秒的预测](figures/prediction_timeline.png)','','![源内部验证](figures/source_validation.png)','','## 记录与结论','',
            ('本次策略高于纯监督。' if delta>0 else '本次策略仍未超过纯监督。')+('相比上次半监督有所恢复。' if old_delta>0 else '相比上次半监督也未改善。'),
            '这是甲留出、seed42的探索性跟进；历史甲分数已见。固定7轮预算来自上次源内部选轮，本轮没有追加候选或按甲结果调参。三次源内诊断各7轮，每组全流程763次更新。',
            f'PyTorch配对进程峰值分配{max(r["peak_gpu_memory_mib_paired_process"] for r in records.values()):.2f} MiB；两组共享标签编码。相同预算指有标签曝光和更新次数，半监督有额外无标签运算。',
            '独立核验：保存预测和段级指标重算、数据人员隔离、相同标签输入/特征/初始化/更新、预热一致、ramp和严格门槛、源码及检查点哈希、冻结编码器、检查点重载均通过。','',
            '[完整阶段记录](../../../step/056-2026-10-28-kayakphasenet-warmup-strict-pilot.md) · [核验结果](audit.json) · [筛选诊断](training_diagnostics.json)','',
            '最终模型：']
    for arm,r in records.items():lines.append(f'- [{arm}：last.pt](../../../runs/{r["run_id"]}/checkpoints/last.pt)')
    lines.insert(lines.index('最终模型：')+1,'')
    lines+=['','last.pt保存TCN和完整训练状态；冻结SLIP通过checkpoint内原始路径和SHA256恢复。best_val.pt是本轮真实源内折最佳。','']
    (dest/'report.md').write_text('\n'.join(lines))
    source_paths=[exp/'summary.json',exp/'audit.json']+[ROOT/'runs'/r['run_id']/'metrics.json' for _,r in compare]
    (dest/'analysis_sources.json').write_text(json.dumps({str(p):sha(p) for p in source_paths},ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({'report':str(dest/'report.md'),**diag},ensure_ascii=False),flush=True)

if __name__=='__main__':main()
