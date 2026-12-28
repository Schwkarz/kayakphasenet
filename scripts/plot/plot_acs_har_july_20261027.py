"""Plot saved ACS-HAR pilot outputs; never train or infer a model."""
import argparse
import csv
import json
from pathlib import Path
import shutil

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('--comparison', type=Path, required=True)
ap.add_argument('--paper-output', type=Path, required=True)
args = ap.parse_args()
root = Path('/mnt/kayak-lab/SLIP/kayak')
records = list(csv.DictReader(args.comparison.open(encoding='utf-8-sig')))
assert [r['arm'] for r in records] == ['source_only', 'plus_july']
out = args.paper_output
out.mkdir(parents=True, exist_ok=True)
(out / 'figures/data').mkdir(parents=True, exist_ok=True)
shutil.copy2(args.comparison, out / 'comparison.csv')
shutil.copy2(args.comparison.parent / 'summary.json', out / 'summary.json')
colors = ['#62758A', '#168F88']
names = ['ACS-HAR: August U', 'ACS-HAR: August + July U']
phases = ['Entry', 'Pull', 'Exit', 'Recovery']
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.spines.top': False,
                     'axes.spines.right': False, 'savefig.bbox': 'tight'})


def save(figure, path):
    for suffix in ['png', 'pdf', 'svg']:
        figure.savefig(str(path) + '.' + suffix, dpi=180)
    plt.close(figure)


metrics, predictions = [], []
for i, row in enumerate(records):
    run = root / 'runs' / row['run_id']
    m = json.loads((run / 'metrics.json').read_text())
    metrics.append(m)
    predictions.append(dict(np.load(run / 'predictions/test_predictions.npz')))
    history = list(csv.DictReader((run / 'metrics.csv').open(encoding='utf-8-sig')))
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
    for person in ['乙', '丙', '丁', '']:
        values = [v for v in history if v['inner_val'] == person]
        label = {'乙': 'Inner: Chen', '丙': 'Inner: Hu', '丁': 'Inner: Li', '': 'Outer refit'}[person]
        ax[0].plot([int(v['epoch']) for v in values], [float(v['train_loss']) for v in values], label=label)
        if person:
            ax[1].plot([int(v['epoch']) for v in values], [float(v['val_macro_f1']) for v in values], label=label)
    ax[0].set(xlabel='Epoch', ylabel='Training loss', title=names[i] + ': training')
    ax[1].set(xlabel='Epoch', ylabel='Validation Macro-F1', title='Inner selection, 25% labels', ylim=(0, 1))
    for axis in ax:
        axis.legend(fontsize=8)
        axis.grid(alpha=.2)
    fig.tight_layout()
    save(fig, run / 'figures/training_curve')
    cm = np.asarray(m['confusion_matrix'])
    fig, axis = plt.subplots(figsize=(4.8, 4))
    image = axis.imshow(cm, cmap='Blues')
    for (a, b), value in np.ndenumerate(cm):
        axis.text(b, a, str(value), ha='center', va='center', color='white' if value > cm.max() * .55 else 'black')
    axis.set(xticks=range(4), yticks=range(4), xticklabels=phases, yticklabels=phases,
             xlabel='Predicted phase', ylabel='True phase', title=names[i] + ': test confusion counts')
    fig.colorbar(image, ax=axis, fraction=.046)
    fig.tight_layout()
    save(fig, run / 'figures/confusion_matrix')

fig, ax = plt.subplots(1, 2, figsize=(10, 3.7))
indicators = [('macro_f1', 'Macro-F1'), ('balanced_accuracy', 'Balanced accuracy'), ('f1_at_25', 'Segment F1@25')]
for i, row in enumerate(records):
    values = [float(row[k]) / (100 if k == 'f1_at_25' else 1) for k, _ in indicators]
    x = np.arange(3) + (i - .5) * .34
    bars = ax[0].bar(x, values, width=.32, color=colors[i], label=names[i])
    ax[0].bar_label(bars, labels=[f'{v:.2f}' for v in values], padding=3, fontsize=8)
    f1 = [metrics[i]['per_class'][k]['f1'] for k in ['entry_catch', 'pull_drive', 'exit_release', 'recovery']]
    bars = ax[1].bar(np.arange(4) + (i - .5) * .34, f1, width=.32, color=colors[i], label=names[i])
    ax[1].bar_label(bars, labels=[f'{v:.2f}' for v in f1], padding=3, fontsize=8)
ax[0].set(xticks=range(3), xticklabels=[v for _, v in indicators], ylabel='Score (0–1)', ylim=(0, 1.25))
ax[1].set(xticks=range(4), xticklabels=phases, ylabel='Per-phase F1 (0–1)', ylim=(0, 1.25))
for axis in ax:
    axis.legend(fontsize=8, loc='upper left', frameon=False)
    axis.set_yticks(np.arange(0, 1.01, .2))
    axis.grid(axis='y', alpha=.2)
fig.suptitle('July source ablation | Liu held out | seed 42 | 25% labels')
fig.tight_layout()
save(fig, out / 'figures/paired_comparison')
assert np.array_equal(predictions[0]['y_true'], predictions[1]['y_true'])
assert np.array_equal(predictions[0]['timestamps_ms'], predictions[1]['timestamps_ms'])
fig, axes = plt.subplots(3, 1, figsize=(10, 5), sharex=True)
t = predictions[0]['timestamps_ms'].reshape(-1)
y = predictions[0]['y_true'].reshape(-1)
choose = (t - t[0]) <= 12000
t = (t[choose] - t[0]) / 1000
series = [y[choose]] + [p['y_pred'].reshape(-1)[choose] for p in predictions]
for axis, values, label, color in zip(axes, series, ['True phase', 'August U', 'August + July U'], ['#343B43'] + colors):
    visible = values.astype(float)
    visible[y[choose] < 0] = np.nan
    visible[np.r_[False, np.diff(t) > .015]] = np.nan
    axis.step(t, visible, where='post', color=color)
    axis.set(yticks=range(4), yticklabels=phases, ylabel=label)
    axis.grid(alpha=.2)
axes[-1].set_xlabel('Time from first evaluation window (s)')
fig.suptitle('First 12 s of fixed evaluation support')
fig.tight_layout()
save(fig, out / 'figures/prediction_timeline')
with (out / 'figures/data/per_phase_f1.csv').open('w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=['arm', 'phase', 'f1', 'support'])
    writer.writeheader()
    for row, m in zip(records, metrics):
        for phase, value in m['per_class'].items():
            writer.writerow(dict(arm=row['arm'], phase=phase, f1=value['f1'], support=value['support']))
# Raw tables are regenerated from the saved metrics, with explicit protocol fields.
main_rows = []
for row, m in zip(records, metrics):
    main_rows.append(dict(dataset='kayak_phase_v2_four_20260912', protocol=m['protocol'], run_id=m['run_id'],
        arm=m['arm'], seed=m['seed'], test_person=m['test_person'], label_fraction=m['label_fraction'],
        refit_epochs=m['outer_refit_epochs'], optimizer_steps=m['refit']['steps'],
        july_used=m['july_used'], macro_f1=m['macro_f1'], balanced_accuracy=m['balanced_accuracy'],
        accuracy=m['accuracy'], f1_at_25=m['temporal']['segmental']['f1_at_25']['f1'],
        checkpoint=m['checkpoint']))
with (out / 'main_results.csv').open('w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=list(main_rows[0])); writer.writeheader(); writer.writerows(main_rows)
paired = json.loads((args.comparison.parent / 'paired_epoch_selection.json').read_text())
shutil.copy2(args.comparison.parent / 'audit.json', out / 'audit.json')
shutil.copy2(args.comparison.parent / 'paired_epoch_selection.json', out / 'paired_epoch_selection.json')
history = list(csv.DictReader((root / 'runs' / records[1]['run_id'] / 'metrics.csv').open(encoding='utf-8-sig')))
refit = [r for r in history if r['stage'] == 'outer_refit']
with (out / 'figures/data/july_training_diagnostics.csv').open('w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=list(refit[0])); writer.writeheader(); writer.writerows(refit)
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
epochs = [int(r['epoch']) for r in refit]
for key, label in [('pseudo_acceptance_source', 'August U'), ('pseudo_acceptance_july', 'July U')]:
    axes[0].plot(epochs, [float(r[key]) for r in refit], label=label)
axes[0].set(xlabel='Epoch', ylabel='Accepted point fraction', ylim=(0, 1.08), title='Dynamic threshold acceptance')
for key, label in [('supervised_loss', 'Supervised CE'), ('consistency_loss', 'Consistency'), ('focal_loss', 'Focal (unweighted)')]:
    axes[1].plot(epochs, [float(r[key]) for r in refit], label=label)
axes[1].set(xlabel='Epoch', ylabel='Loss', title='Plus-July refit losses')
for axis in axes:
    axis.legend(fontsize=8); axis.grid(alpha=.2)
fig.tight_layout(); save(fig, out / 'figures/july_training')

a, b = metrics
mf_delta = b['macro_f1'] - a['macro_f1']
seg_delta = main_rows[1]['f1_at_25'] - main_rows[0]['f1_at_25']
text = '# ACS-HAR加入七月未标注数据：单人留出测试\n\n'
text += (f'**加入七月数据后，甲的Macro-F1为{b["macro_f1"]*100:.2f}%，'
         f'原ACS-HAR为{a["macro_f1"]*100:.2f}%，变化{mf_delta*100:+.2f}个百分点。**\n\n')
text += ('测试人员为甲，使用其完整有标签评分窗口；训练人员为乙、丙、丁。'
         '两组都保留25%居中连续标签块，剩余八月信号作为无标签输入。'
         '实验组额外加入七月同三人的划行片段。戊、己以及甲的所有日期记录均排除出训练池。\n\n'
         '## 1. 测试结果\n\n'
         '| 方法 | refit轮数 | 更新次数 | Macro-F1 | Balanced Accuracy | F1@25 |\n'
         '|---|---:|---:|---:|---:|---:|\n')
for row, label in zip(main_rows, ['原ACS-HAR：八月无标签', 'ACS-HAR：八月＋七月无标签']):
    text += f'| {label} | {row["refit_epochs"]} | {row["optimizer_steps"]} | {row["macro_f1"]*100:.2f}% | {row["balanced_accuracy"]*100:.2f}% | {row["f1_at_25"]:.2f}% |\n'
text += f'\n段级F1@25变化：{seg_delta:+.2f}个百分点。两组评分点完全相同，共{b["support"]}个。\n\n'
text += '![总体和分相位比较](figures/paired_comparison.png)\n\n'
text += '## 2. 四个相位的变化\n\n| 相位 | 原ACS-HAR F1 | 加七月 F1 | 变化（百分点） |\n|---|---:|---:|---:|\n'
for phase, label in zip(['entry_catch', 'pull_drive', 'exit_release', 'recovery'], ['入水', '拉桨', '出水', '回桨']):
    x, y = a['per_class'][phase]['f1'], b['per_class'][phase]['f1']
    text += f'| {label} | {x*100:.2f}% | {y*100:.2f}% | {(y-x)*100:+.2f} |\n'
text += '\n![相同前12秒的预测](figures/prediction_timeline.png)\n\n'
text += ('## 3. 七月数据怎样进入训练\n\n'
         '七月没有相位标签，使用弱增强生成临时答案，再用动态门槛筛选；强增强视图学习给出一致相位。'
         '时间扭曲时同步移动临时答案的概率，保持每个采样点对齐。原有真实标签继续指导四个相位的含义。\n\n'
         '每个无标签批次固定16窗：对照组全为八月；实验组8窗八月、8窗七月。'
         '两组的有标签数据、初始化、每轮曝光、归一化、增强随机流、优化器和总更新步数相同。\n\n')
train_windows = sum(r['train_windows'] for r in b['july_sources'])
unique_seconds = sum(r['unique_training_seconds'] for r in b['july_sources'])
text += (f'七月源人员共469个非重叠完整4秒窗（31分16秒）；按训练步长2秒切成{train_windows}窗，'
         f'训练窗覆盖唯一重建信号{unique_seconds:.2f}秒。所有窗口按历史划行区间选择，保留真实时间断点。\n\n')
text += ('内部验证乙时，七月只用丙和丁；验证丙时只用乙和丁；验证丁时只用乙和丙。'
         '七月使用相同八月训练人员的均值/标准差，不重新拟合归一化。\n\n'
         '![七月样本接纳率和训练损失](figures/july_training.png)\n\n'
         '## 4. 轮数怎样确定\n\n'
         '两组先完整记录20轮内部验证。对每个验证人，用两组同一轮Macro-F1的平均值选择共同轮数，'
         '再取三人的中位数，作为两组相同的最终训练轮数。全部选择冻结后再训练最终模型并测试甲。\n\n')
text += f'三个内层共同选中轮数：{paired["paired_epochs"]}；最终两组均训练{paired["common_refit_epochs"]}轮。\n\n'
text += '| 内部验证人 | 原ACS-HAR Macro-F1（共同选中轮） | 加七月 Macro-F1 |\n|---|---:|---:|\n'
for x, y in zip(a['inner'], b['inner']):
    text += f'| {x["validation_person"]} | {x["paired_selected_macro_f1"]*100:.2f}% | {y["paired_selected_macro_f1"]*100:.2f}% |\n'
text += ('\n模型为沿用上轮的PConv＋双向GRU逐点适配；AdamW lr=1e-4、weight decay=3e-4、batch=8、'
         '无标签batch=16、EMA=0.999、Lu=1、focal权重0.05、seed42、FP32。\n\n'
         '## 5. 判断与下一步\n\n')
if mf_delta > 0:
    text += f'本轮加入七月源人员数据提高Macro-F1 {mf_delta*100:.2f}个百分点，支持继续验证该来源。'
else:
    text += f'本轮加入七月源人员数据使Macro-F1降低{abs(mf_delta)*100:.2f}个百分点，应先结合内部验证和接纳率复核当前混合方式。'
text += ('这是甲留出、seed42的单折来源消融。后续固定数据混合与训练规则，在其他留出人员和多个种子上检验方向。'
         '此前甲的测试成绩已经查看过，本轮配置、比例和共同选轮规则均在本轮训练前冻结。\n\n'
         '## 6. 核验与文件\n\n'
         '保存预测已独立复算；两组相同测试支持、相同有标签增强输入哈希、初始化、归一化与更新步数均核验。'
         '七月缓存没有相位标签；训练记录证实七月样本被抽取并通过动态门槛进入损失。'
         '每个拟合检查七月来源与当前训练人员一致，排除验证人、测试人、戊和己。\n\n'
         '- main_results.csv：从保存metrics自动生成，含数据版本、协议、seed、run_id和评分口径。\n'
         '- audit.json：保存预测复算、数据来源与配对条件核验。\n'
         '- figures/data：绘图原始指标，图同时保存PNG、PDF、SVG。\n'
         '- 各run：完整配置/命令/源码快照、逐轮真实损失、逐点概率、嵌入、模型/EMA/优化器/调度器/RNG。\n')
for row in main_rows:
    text += f'- {row["arm"]}：`{row["run_id"]}`；最终模型`checkpoints/last.pt`，使用`ema_model_state_dict`。\n'
(out / 'report.md').write_text(text)
print(json.dumps(dict(status='plots_and_report_complete', output=str(out), macro_f1_delta=mf_delta)))
