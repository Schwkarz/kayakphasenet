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
    dest=ROOT/'paper/results/20261030_kayakphase_acs_august_expanded';dest.mkdir(parents=True,exist_ok=False)
    figs=dest/'figures';(figs/'data').mkdir(parents=True)
    records={a:load(ROOT/'runs'/name/'metrics.json') for a,name in s['runs'].items()}
    sup,new=records['supervised'],records['ssl'];old=load(ROOT/'runs'/s['protocol']['historical_ssl_run']/'metrics.json')
    compare=[('supervised',sup),('previous_ssl',old),('expanded_ssl',new)]
    labels=['Supervised','Original pool SSL','Expanded pool SSL'];colors=['#526D8B','#CF8B5A','#0D9488']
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
    extra=load(ROOT/s['protocol']['extra_unlabeled_manifest'])
    pool_rows=[{'person':p,'windows':n,'role':'new_unlabeled' if p in ['庚','辛'] else 'original_unlabeled'} for p,n in new['refit']['unlabeled_pool_counts'].items()]
    write_csv(figs/'data/unlabeled_pool_counts.csv',pool_rows)
    fig,a=plt.subplots(figsize=(7,4));names={'乙':'Chen','丙':'Hu','丁':'Li','庚':'Wang (new)','辛':'Xu (new)'}
    bars=a.bar([names[x['person']] for x in pool_rows],[x['windows'] for x in pool_rows],color=['#94A3B8']*3+['#0D9488']*2)
    a.bar_label(bars,padding=2);a.set_ylabel('Unlabeled windows (4 s, stride 2 s)');a.set_ylim(0,max(x['windows'] for x in pool_rows)*1.2)
    a.set_title('Unlabeled pool: 208 original + 186 added = 394 windows');fig.tight_layout();save(fig,figs/'unlabeled_pool')
    final_draws={p:sum(int(x['unlabeled_draws_'+p]) for x in outer) for p in new['refit']['unlabeled_people']}
    diag.update(unlabeled_pool_windows=394,extra_windows=186,extra_unique_seconds=376,unlabeled_window_draws=final_draws,
        extra_people_wear_side='unknown; user-confirmed Mao/Qian excluded',
        accepted_by_class={p:sum(int(x['pseudo_accepted_'+p]) for x in outer) for p in PHASES})
    (dest/'training_diagnostics.json').write_text(json.dumps(diag,ensure_ascii=False,indent=2)+'\n')
    lines=['# KayakPhaseNet：增加八月未标注运动员的数据','',
        f'**新增庚、辛的未标注数据后，Macro-F1为{new["macro_f1"]:.2%}；比原未标注池变化{old_delta:+.2f}个百分点，比纯监督变化{delta:+.2f}个百分点。**','',
        '## 这次怎么做','',
        '有标签数据仍用乙、丙、丁各25%，甲留作测试。预热2轮、逐渐加入伪标签3轮、完整半监督2轮，总计7轮、252次更新，门槛至少90%。模型、增强、优化器与上一轮相同。',
        '原未标注池208窗，加入庚88窗、辛98窗后变为394窗。新增信号去重后共376秒，约6分16秒。两人只提供信号，不提供相位答案；原标注数量不增加。抽样仍为每步16个未标注窗口，总更新次数不增加。',
        '戊、己已按用户确认排除，甲的任何记录和七月数据都不进训练。庚、辛的佩戴侧尚无确认，记录为未知；人员及划行区间依据已有会次映射和历史活动记录。庚旧视频相位配对不可靠，本次没有使用那份标签。','',
        '![未标注池构成](figures/unlabeled_pool.png)','','## 结果对比','',
        '| 方法 | Macro-F1 | 段级F1@25 |','|---|---:|---:|']
    for name,r in [('纯监督',sup),('原池半监督：预热＋严格筛选',old),('扩充八月未标注池',new)]:
        lines.append(f'| {name} | {r["macro_f1"]:.2%} | {r["temporal"]["segmental"]["f1_at_25"]["f1"]:.2f} |')
    lines+=['','![总体与四相位](figures/comparison.png)','','| 相位 | 纯监督F1 | 原池半监督F1 | 扩充池半监督F1 |','|---|---:|---:|---:|']
    for p,name in zip(PHASES,CN):lines.append(f'| {name} | {sup["per_class"][p]["f1"]:.2%} | {old["per_class"][p]["f1"]:.2%} | {new["per_class"][p]["f1"]:.2%} |')
    lines+=['','![相同12秒的预测](figures/prediction_timeline.png)','','## 新增数据有没有参与训练','',
        f'最终拟合中，庚的窗口共抽取{final_draws["庚"]}次，辛共抽取{final_draws["辛"]}次；次数包含重复抽样。前2轮不使用未标注信号，后5轮伪标签接纳率为{accepted/considered:.2%}。接纳率是通过筛选的比例。',
        '![预热、门槛与接纳率](figures/training_schedule.png)','','![源内部验证](figures/source_validation.png)','','## 结论与记录','',
        ('扩大未标注池后，比原池半监督有所提高。' if old_delta>0 else '扩大未标注池后，未超过原池半监督。')+('本次高于纯监督。' if delta>0 else '本次仍低于纯监督。'),
        '这是甲留出、seed42的一次固定方案小测试，历史甲结果已见；本轮没有按测试分数重新选参数。作为未标注人员队列消融保存，正式多人与多seed论文主表保持原结果。',
        f'配对进程峰值分配显存{max(r["peak_gpu_memory_mib_paired_process"] for r in records.values()):.2f} MiB。GPU FP32确定性运行；纯监督参数和测试概率精确复现历史基线。两组均含三次源内部7轮诊断，最终7轮，全流程每组763次更新。',
        '原始信号重建、人员隔离、真实曝光、同预算、预热与门槛、源文件及模型哈希、保存预测指标复算和检查点重载均通过核验。', '',
        '[阶段记录](../../../step/057-2026-10-30-kayakphasenet-expanded-august-unlabeled.md) · [核验结果](audit.json) · [训练诊断](training_diagnostics.json)','','最终模型：','']
    for arm,r in records.items():lines.append(f'- [{arm}：last.pt](../../../runs/{r["run_id"]}/checkpoints/last.pt)')
    lines+=['','last.pt保存最终TCN和训练状态，冻结SLIP按checkpoint记录的外部路径与SHA256恢复。best_val.pt保存真实源内验证最佳模型。下一步优先核对源内部验证数据上高置信出水伪标签的正确率和边界位置。','']
    (dest/'report.md').write_text('\n'.join(lines))
    source_paths=[exp/'summary.json',exp/'audit.json']+[ROOT/'runs'/r['run_id']/'metrics.json' for _,r in compare]
    (dest/'analysis_sources.json').write_text(json.dumps({str(p):sha(p) for p in source_paths},ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({'report':str(dest/'report.md'),**diag},ensure_ascii=False),flush=True)

if __name__=='__main__':main()
