"""Summarize saved source selection and the fixed three-seed prior correction."""
from pathlib import Path
import importlib.util
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path('/mnt/kayak-lab/SLIP/kayak')
SOURCE = ROOT / 'experiments/kayakphase_temporal_decode/20261030_source_only'
FINAL = ROOT / 'experiments/kayakphase_temporal_decode/20261030_final'
DEST = ROOT / 'paper/results/20261030_kayakphase_prior_correction'
SPEC = importlib.util.spec_from_file_location('report_helpers', Path(__file__).with_name('plot_kayakphase_full_improve_20261030.py'))
H = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(H)

def main():
    source = H.load(SOURCE / 'source_summary.json')
    selection = H.load(SOURCE / 'selection.json')
    final = H.load(FINAL / 'summary.json')
    assert H.load(SOURCE / 'audit.json')['status'] == 'passed'
    assert H.load(FINAL / 'audit.json')['status'] == 'passed'
    assert final['status'] == 'completed'
    assert selection['selected_candidate']['id'] == 'logprior03'
    assert max(source['results'], key=lambda r: r['mean_macro_f1'])['candidate'] == selection['selected_candidate']
    rows = sorted(final['results'], key=lambda r: r['seed'])
    assert [r['seed'] for r in rows] == [42, 43, 44]
    historical = H.load(ROOT / 'runs/20260914_230227_348403_labelbudget_e2_f100_testp01_seed42/metrics.json')['macro_f1']
    assert abs(rows[0]['baseline_point']['macro_f1'] - historical) < 1e-12
    DEST.mkdir(parents=True, exist_ok=True)
    figs = DEST / 'figures'; data = figs / 'data'
    data.mkdir(parents=True, exist_ok=True)
    comparisons = []
    for r in rows:
        comparisons.append(dict(seed=r['seed'], run_id=r['run_id'], input_run_id=r['input_run_id'],
            baseline_macro_f1=r['baseline_point']['macro_f1'], corrected_macro_f1=r['point']['macro_f1'],
            delta_pp=100*(r['point']['macro_f1']-r['baseline_point']['macro_f1']),
            baseline_accuracy=r['baseline_point']['accuracy'], corrected_accuracy=r['point']['accuracy'],
            baseline_f1_at_25=r['baseline_temporal']['segmental']['f1_at_25']['f1'],
            corrected_f1_at_25=r['temporal']['segmental']['f1_at_25']['f1'],
            elapsed_decode_seconds=r['elapsed_decode_seconds'], checkpoint=r['checkpoint']))
    H.write_csv(DEST/'paired_results.csv', comparisons)
    H.write_csv(data/'paired_results.csv', comparisons)
    base = np.array([r['baseline_macro_f1'] for r in comparisons])
    new = np.array([r['corrected_macro_f1'] for r in comparisons])
    aggregate = []
    for name, values in [('original', base), ('prior_correction', new)]:
        aggregate.append(dict(method=name, seeds='42;43;44', macro_f1_mean=values.mean(),
                              macro_f1_std=values.std(ddof=1), n=3))
    H.write_csv(DEST/'aggregate_results.csv', aggregate)
    source_rows = []
    for r in source['results']:
        source_rows.append(dict(candidate=r['candidate']['id'], mean_macro_f1=r['mean_macro_f1'],
            delta_pp=100*(r['mean_macro_f1']-selection['identity_mean_macro_f1']),
            **{k+'_macro_f1':r['folds'][k]['point']['macro_f1'] for k in ['p02','p03','p04']}))
    H.write_csv(DEST/'all_source_candidates.csv', source_rows)
    H.write_csv(data/'all_source_candidates.csv', source_rows)
    phases = []
    for phase, title in zip(H.PHASES, H.PHASE_CN):
        b = np.array([r['baseline_point']['per_class'][phase]['f1'] for r in rows])
        n = np.array([r['point']['per_class'][phase]['f1'] for r in rows])
        phases.append(dict(phase=phase, title=title, baseline_mean=b.mean(), corrected_mean=n.mean(),
            baseline_std=b.std(ddof=1), corrected_std=n.std(ddof=1), delta_pp=100*(n.mean()-b.mean())))
    H.write_csv(data/'per_class_f1.csv', phases)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
                         'svg.fonttype':'none','pdf.fonttype':42})
    fig, axes = plt.subplots(1, 2, figsize=(11,4.5), gridspec_kw={'width_ratios':[2,1]})
    x = np.arange(3)
    for offset, values, label, color in [(-.18,base,'Original','#64748B'),(.18,new,'Prior correction','#0D9488')]:
        bars = axes[0].bar(x+offset, values*100, .34, label=label, color=color)
        axes[0].bar_label(bars,fmt='%.2f',padding=3)
    axes[0].axhline(historical*100,color='#A8556A',ls='--',lw=1,label=f'Historical seed 42: {historical:.2%}')
    axes[0].set_ylim(0,105); axes[0].set_ylabel('Liu test Macro-F1 (%)')
    axes[0].set_xticks(x,['Seed 42','Seed 43','Seed 44'])
    axes[0].legend(loc='upper center',bbox_to_anchor=(.5,-.13),fontsize=9,ncol=2,frameon=False)
    bars = axes[1].bar(x,(new-base)*100,color=['#0D9488' if d>0 else '#A8556A' for d in new-base])
    axes[1].bar_label(bars,fmt='%+.2f',padding=4)
    axes[1].axhline(0,color='#64748B',lw=.8)
    axes[1].set_xticks(x,['42','43','44']); axes[1].set_xlabel('Seed')
    axes[1].set_ylabel('Change (percentage points)'); axes[1].margins(y=.3)
    for ax in axes: ax.grid(axis='y',alpha=.2); ax.set_axisbelow(True)
    fig.suptitle('Fixed source-selected correction | same original model weights')
    fig.tight_layout(); H.save_figure(fig,figs/'paired_seed_f1')
    fig, ax = plt.subplots(figsize=(8.5,4.5))
    for offset,key,std,label,color in [(-.18,'baseline_mean','baseline_std','Original','#64748B'),(.18,'corrected_mean','corrected_std','Prior correction','#0D9488')]:
        bars=ax.bar(np.arange(4)+offset,[p[key]*100 for p in phases],.34,
                    yerr=[p[std]*100 for p in phases],capsize=3,label=label,color=color)
        ax.bar_label(bars,fmt='%.1f',padding=8,fontsize=9)
    ax.set_xticks(np.arange(4),H.PHASE_EN); ax.set_ylim(0,108)
    ax.set_ylabel('Liu per-class F1 (%)'); ax.set_title('Mean and sample SD across three seeds')
    ax.legend(loc='upper center',bbox_to_anchor=(.5,-.1),ncol=2,frameon=False)
    ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True);fig.tight_layout()
    H.save_figure(fig,figs/'per_class_f1')
    fig, ax = plt.subplots(figsize=(9,5))
    ranked=sorted(source_rows,key=lambda r:-r['delta_pp'])
    bars=ax.barh(range(len(ranked)),[r['delta_pp'] for r in ranked],
                 color=['#0D9488' if r['candidate']=='logprior03' else '#A8B8C7' for r in ranked])
    ax.bar_label(bars,fmt='%+.3f',padding=4,fontsize=9)
    ax.set_yticks(range(len(ranked)),[r['candidate'] for r in ranked]);ax.invert_yaxis()
    ax.set_xlabel('Source mean Macro-F1 change vs original (percentage points)')
    ax.set_title('All 10 predeclared source candidates | Chen, Hu, Li only')
    ax.margins(x=.2);ax.grid(axis='x',alpha=.2);ax.set_axisbelow(True);fig.tight_layout()
    H.save_figure(fig,figs/'source_selection')
    wins=int((new>base).sum()); delta=100*(new.mean()-base.mean())
    met=bool(new[0]>historical and new.mean()>base.mean())
    lead=(f'甲的seed42 Macro-F1从{historical:.2%}变为**{new[0]:.2%}**（{100*(new[0]-historical):+.2f}个百分点）。'
          f'三次平均从{base.mean():.2%}变为**{new.mean():.2%}**（{delta:+.2f}个百分点），{wins}/3次高于各自原模型。')
    verdict=('seed42超过78.55%，三个种子的平均也提高了。' if met else 'seed42超过78.55%；三个种子的平均没有提高。' if new[0]>historical else '本次尚未超过78.55%的目标。')
    lines=['# KayakPhaseNet：全部标签下的输出概率修正','','**'+verdict+'**','',lead,'',
        '## 做了什么','',
        '复用原来的KayakPhaseNet，在输出后加一小步：参考乙、丙、丁的标签中四个相位各占多少，轻微调整四个预测分数，再选最高的一类。几个分数接近时，这一步更容易改变判断。',
        '训练使用乙、丙、丁的全部现有标签，甲继续作为测试对象。三个原模型各训练4轮、68次更新；这一步额外训练0轮，直接使用它们已经保存的预测。','',
        r"$$p'_c=\frac{p_c\,\pi_c^{0.3}}{\sum_k p_k\,\pi_k^{0.3}},\qquad \pi_c=\frac{n_c+1}{N+4}$$",'',
        '这里，p是原模型的分数，π是训练标签中的相位占比，0.3控制修正力度。这是有标签统计驱动的后处理；八月无标签数据没有参与这项改进。所选修正逐点计算，可接在模型输出后使用。','',
        '## 三次测试全部结果','',
        '| 随机种子 | 原模型Macro-F1 | 修正后Macro-F1 | 变化 |','|---|---:|---:|---:|']
    for r in comparisons:lines.append(f"| {r['seed']} | {r['baseline_macro_f1']:.2%} | {r['corrected_macro_f1']:.2%} | {r['delta_pp']:+.2f}个百分点 |")
    lines += [f'| 平均±标准差 | {base.mean():.2%}±{100*base.std(ddof=1):.2f}个百分点 | {new.mean():.2%}±{100*new.std(ddof=1):.2f}个百分点 | {delta:+.2f}个百分点 |','',
        '![三次测试对照](figures/paired_seed_f1.png)','',
        '![四个相位的变化](figures/per_class_f1.png)','',
        '| 相位 | 原模型平均F1 | 修正后平均F1 | 变化 |','|---|---:|---:|---:|']
    for r in phases:lines.append(f"| {r['title']} | {r['baseline_mean']:.2%} | {r['corrected_mean']:.2%} | {r['delta_pp']:+.2f}个百分点 |")
    seg_base=np.mean([r['baseline_f1_at_25'] for r in comparisons]);seg_new=np.mean([r['corrected_f1_at_25'] for r in comparisons])
    lines += ['',f'按完整相位片段计算，三次平均段级F1@25为{seg_base:.2f} → {seg_new:.2f}。','',
        '这项修正会提高训练中占比较大的回桨的相对分数。seed42的回桨识别受益；seed44的入水、出水召回下降，整体反而变差。同一修正规则对不同种子的收益不一致。','',
        '## 为什么选0.3','',
        f'预先固定10种候选：原预测、4种短窗口平滑、3种相位转移处理、2种概率修正。乙、丙、丁轮流留一人验证，每折的统计只用另外两人。概率修正0.3的三折平均最高：{selection["identity_mean_macro_f1"]:.2%} → {selection["mean_macro_f1"]:.2%}（+{selection["delta"]*100:.3f}个百分点）。随后固定这一项，对甲的三个原模型分别测试。',
        '','![全部源域候选](figures/source_selection.png)','',
        '候选代码含短时平滑和Viterbi，因此实验目录名为temporal_decode；最终选中的是逐点概率修正，不依赖后续时刻。','',
        '## 成本和复用','',
        f'源域全部候选计算耗时{source["elapsed_seconds"]:.1f}秒。甲的15200个有效点，单次概率修正平均{np.mean([r["elapsed_decode_seconds"] for r in comparisons])*1000:.3f}毫秒；这是对已有概率的处理时间。复用原模型的1,778,436个可训练参数与冻结SLIP编码器，额外保存4个类别先验和一个力度参数。',
        '原模型在4080 GPU上训练；本次只对保存的四类概率做CPU计算，没有新增神经网络前向。基线与修正方法使用完全相同的三份模型权重。','',
        '此前降低学习率、EMA、半监督与细节支路的完整结果保存在[前一轮报告](../20261030_kayakphase_full_combined/report.md)。',
        '甲已经用于前序方法探索。本次力度由源域验证选定；下一步固定这套规则，在其他运动员的留人测试中检验收益。','',
        '## 文件','',
        '- [全部源域候选数值](all_source_candidates.csv)',
        '- [三个种子的完整对照](paired_results.csv)',
        '- [推理接入说明](../../../src/main/kayakphase_prior_inference_20261030/README.md)',
        '- [固定先验参数](../../../src/main/kayakphase_prior_inference_20261030/exported_prior.json)',
        '- [三种子汇总](aggregate_results.csv)',
        '- [阶段059](../../../step/059-2026-10-30-kayakphasenet-prior-correction.md)',
        '- [源域独立审计](../../../experiments/kayakphase_temporal_decode/20261030_source_only/audit.json)',
        '- [最终独立审计](../../../experiments/kayakphase_temporal_decode/20261030_final/audit.json)']
    for r in rows:lines.append(f'- [seed{r["seed"]}修正状态](../../../runs/{r["run_id"]}/checkpoints/last.pt)；对应原模型 `{r["input_run_id"]}`。')
    lines+=['','修正状态文件记录类别先验、修正力度、基础模型路径和SHA；基础模型checkpoint保留优化器、调度器与随机状态。','']
    (DEST/'report.md').write_text('\n'.join(lines))
    conclusion=dict(status='completed',candidate='logprior03',seed42_macro_f1=float(new[0]),historical_macro_f1=historical,
        selected_mean_macro_f1=float(new.mean()),original_mean_macro_f1=float(base.mean()),
        selected_std=float(new.std(ddof=1)),original_std=float(base.std(ddof=1)),mean_delta_pp=delta,
        positive_seeds=wins,seed42_exceeds_historical=bool(new[0]>historical),mean_exceeds_original=bool(new.mean()>base.mean()),meets_seed42_and_mean_target=met,source_delta_pp=selection['delta']*100,
        extra_training_steps=0,extra_neural_parameters=0,unlabeled_contribution=False)
    H.dump(DEST/'conclusions.json',conclusion)
    paths=[SOURCE/'source_summary.json',SOURCE/'selection.json',SOURCE/'audit.json',FINAL/'summary.json',FINAL/'audit.json']
    H.dump(DEST/'analysis_sources.json',{str(p):H.digest(p) for p in paths})
    print(json.dumps(conclusion,ensure_ascii=False),flush=True)

if __name__=='__main__':main()
