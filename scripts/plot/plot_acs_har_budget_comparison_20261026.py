"""Audit and summarize the three saved pilot runs without training or inference."""
import argparse
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path('/mnt/kayak-lab/SLIP/kayak')
ap = argparse.ArgumentParser()
ap.add_argument('--output', type=Path, required=True)
args = ap.parse_args()
out = args.output
out.mkdir(parents=True, exist_ok=True)
(out / 'figures/data').mkdir(parents=True, exist_ok=True)
spec = importlib.util.spec_from_file_location('audit_common_four', ROOT / 'src/main/common_four_deterministic/common_four.py')
common = importlib.util.module_from_spec(spec)
spec.loader.exec_module(common)
ids = ['20261026_acshar_pilot_supervised_liu_seed42',
       '20261026_acshar_supervised_fixed20_liu_seed42',
       '20261026_acshar_pilot_acs_har_liu_seed42']
names = ['Supervised: inner-selected 1 epoch', 'Supervised: fixed 20 epochs', 'ACS-HAR: inner-selected 20 epochs']
short = ['Original supervised', 'Supervised, 20 epochs', 'ACS-HAR, 20 epochs']
colors = ['#B3BBC3', '#526D8A', '#148E83']
phases = ['entry_catch', 'pull_drive', 'exit_release', 'recovery']
phase_names = ['Entry', 'Pull', 'Exit', 'Recovery']
records, preds, histories = [], [], []
audit = dict(status='PASS', saved_prediction_metrics_exact=True, runs=[])
registry = list(csv.DictReader((ROOT / 'experiments/experiment_registry.csv').open(encoding='utf-8-sig')))
for run_id in ids:
    run = ROOT / 'runs' / run_id
    m = json.loads((run / 'metrics.json').read_text())
    records.append(m)
    with np.load(run / 'predictions/test_predictions.npz') as p:
        arrays = {k: p[k].copy() for k in p.files}
    preds.append(arrays)
    calc = common.metrics(arrays['y_true'], arrays['y_pred'])
    for k in ['macro_f1', 'balanced_accuracy', 'accuracy', 'support', 'confusion_matrix']:
        assert calc[k] == m[k]
    assert np.array_equal(arrays['probabilities'].argmax(-1), arrays['y_pred'])
    assert np.allclose(arrays['probabilities'].sum(-1), 1., atol=1e-6)
    histories.append(list(csv.DictReader((run / 'metrics.csv').open(encoding='utf-8-sig'))))
    assert all(r['val_loss'] for r in histories[-1] if r['stage'] == 'inner')
    assert all(r['val_loss'] == '' for r in histories[-1] if r['stage'] == 'outer_refit')
    sources = json.loads((run / 'artifacts/source_hashes.json').read_text())
    for path, v in sources.items():
        assert hashlib.sha256(Path(v['snapshot']).read_bytes()).hexdigest() == v['sha256']
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == v['sha256']
    checkpoint = torch.load(run / 'checkpoints/last.pt', map_location='cpu', weights_only=False)
    assert {'optimizer_state_dict', 'scheduler_state_dict', 'rng_state', 'ema_model_state_dict'} <= checkpoint.keys()
    assert checkpoint['train_people'] == ['乙', '丙', '丁']
    assert checkpoint['validation_person'] is None
    assert any(r['run_id'] == run_id and r['status'] == 'completed' for r in registry)
    audit['runs'].append(dict(run_id=run_id, status='PASS', source_snapshots=len(sources),
                              checkpoint_roundtrip_exact=m['checkpoint_roundtrip_exact']))
    del checkpoint
assert all(np.array_equal(preds[0][k], p[k]) for p in preds[1:]
           for k in ['y_true', 'timestamps_ms', 'sample_ids'])
a, b = records[1]['refit'], records[2]['refit']
for key in ['initial_state_sha256', 'exposures_per_epoch', 'steps', 'train_people',
            'class_counts', 'class_weights', 'normalization']:
    assert a[key] == b[key], key
assert records[1]['outer_refit_epochs'] == records[2]['outer_refit_epochs'] == 20
assert records[1]['supplementary_policy']['prior_outer_results_seen'] is True
policy_hash = json.loads((ROOT / 'runs' / ids[1] / 'artifacts/supplementary_policy_hash.json').read_text())
assert hashlib.sha256(Path(policy_hash['path']).read_bytes()).hexdigest() == policy_hash['sha256']
assert hashlib.sha256((ROOT / 'runs' / ids[1] / 'artifacts/budget_control.yaml').read_bytes()).hexdigest() == policy_hash['sha256']
assert len(histories[1]) == 20 and all(v['stage'] == 'outer_refit' for v in histories[1])
audit.update(same_test_support=True, fixed20_pair_same_initialization_and_labeled_steps=True,
             fixed20_updates=a['steps'], supplementary_control_added_after_original_results=True)


def write_csv(path, rows):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save(fig, path):
    for ext in ['png', 'pdf', 'svg']:
        fig.savefig(str(path) + '.' + ext, dpi=180, bbox_inches='tight')
    plt.close(fig)


plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                     'axes.spines.top': False, 'axes.spines.right': False})
table = []
for m in records:
    table.append(dict(run_id=m['run_id'], dataset='kayak_phase_v2_four_20260912', protocol=m['protocol'],
                      seed=42, test_person='甲', label_fraction=.25, refit_epochs=m['outer_refit_epochs'],
                      updates=m['refit']['steps'], accuracy=m['accuracy'], macro_f1=m['macro_f1'],
                      balanced_accuracy=m['balanced_accuracy'],
                      f1_at_25=m['temporal']['segmental']['f1_at_25']['f1'],
                      train_seconds=m['refit']['elapsed_seconds']))
write_csv(out / 'all_runs.csv', table)
phase_rows = [dict(run_id=m['run_id'], phase=k, **m['per_class'][k]) for m in records for k in phases]
write_csv(out / 'figures/data/all_phase_metrics.csv', phase_rows)
fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
for i in range(3):
    vals = [records[i]['macro_f1'], records[i]['balanced_accuracy'], table[i]['f1_at_25'] / 100]
    bars = axes[0].bar(np.arange(3) + (i - 1) * .25, vals, width=.23, color=colors[i], label=short[i])
    axes[0].bar_label(bars, fmt='%.2f', padding=3, fontsize=8)
    vals = [records[i]['per_class'][k]['f1'] for k in phases]
    bars = axes[1].bar(np.arange(4) + (i - 1) * .25, vals, width=.23, color=colors[i], label=short[i])
    axes[1].bar_label(bars, fmt='%.2f', padding=3, fontsize=8)
axes[0].set(xticks=range(3), xticklabels=['Macro-F1', 'Balanced accuracy', 'Segment F1@25'], ylabel='Score (0–1)')
axes[1].set(xticks=range(4), xticklabels=phase_names, ylabel='Per-phase F1 (0–1)')
for axis in axes:
    axis.set_ylim(0, 1.30)
    axis.set_yticks(np.arange(0, 1.01, .2))
    axis.legend(loc='upper left', fontsize=8, frameon=False)
    axis.grid(axis='y', alpha=.2)
fig.suptitle('25% labels | Liu held out | seed 42 | additional supervised budget control')
fig.tight_layout()
save(fig, out / 'figures/matched_budget_comparison')
fig, axes = plt.subplots(3, 1, figsize=(10, 5.4), sharex=True)
t0 = preds[0]['timestamps_ms'].reshape(-1)
sel = t0 - t0[0] <= 12000
t = (t0[sel] - t0[0]) / 1000
y = preds[0]['y_true'].reshape(-1)[sel]
for axis, values, name, color in zip(axes,
        [y, preds[1]['y_pred'].reshape(-1)[sel], preds[2]['y_pred'].reshape(-1)[sel]],
        ['Ground truth', 'Supervised 20', 'ACS-HAR 20'], ['#343B43', colors[1], colors[2]]):
    v = values.astype(float)
    v[y < 0] = np.nan
    v[np.r_[False, np.diff(t) > .015]] = np.nan
    axis.step(t, v, where='post', color=color)
    axis.set(yticks=range(4), yticklabels=phase_names, ylabel=name)
    axis.grid(alpha=.2)
axes[-1].set_xlabel('Time from first evaluation window (s)')
fig.suptitle('Fixed first 12 seconds; same evaluation samples')
fig.tight_layout()
save(fig, out / 'figures/matched_prediction_timeline')

# The additional run has its own complete curves and confusion outputs.
control = ROOT / 'runs' / ids[1]
fig, axis = plt.subplots(figsize=(6, 3.4))
axis.plot([int(r['epoch']) for r in histories[1]], [float(r['train_loss']) for r in histories[1]], color=colors[1])
axis.set(xlabel='Epoch', ylabel='Supervised training loss', title='Fixed 20-epoch supervised refit')
axis.grid(alpha=.2)
save(fig, control / 'figures/training_curve')
fig, axis = plt.subplots(figsize=(5, 4))
cm = np.asarray(records[1]['confusion_matrix'])
im = axis.imshow(cm, cmap='Blues')
for (r, c), value in np.ndenumerate(cm):
    axis.text(c, r, str(value), ha='center', va='center', color='white' if value > cm.max() * .55 else 'black')
axis.set(xticks=range(4), yticks=range(4), xticklabels=phase_names, yticklabels=phase_names,
         xlabel='Predicted phase', ylabel='True phase', title='Supervised, fixed 20 epochs')
fig.colorbar(im, ax=axis)
fig.tight_layout()
save(fig, control / 'figures/confusion_matrix')

delta = records[2]['macro_f1'] - records[1]['macro_f1']
audit['matched_budget_macro_f1_delta'] = delta
scripts = ['scripts/aggregate/summarize_acs_har_pilot_20261026.py',
           'scripts/plot/plot_acs_har_budget_comparison_20261026.py',
           'scripts/plot/plot_acs_har_pilot_20261026.py', 'scripts/eval/audit_acs_har_pilot_20261026.py']
audit['analysis_source_sha256'] = {k: hashlib.sha256((ROOT / k).read_bytes()).hexdigest() for k in scripts}
(out / 'audit.json').write_text(json.dumps(audit, ensure_ascii=False, indent=2) + '\n')
old = out / 'report.md'
if old.exists() and not (out / 'original_pair_report.md').exists():
    shutil.copy2(old, out / 'original_pair_report.md')
text = '# ACS-HAR在皮划艇四相位数据上的小测试\n\n'
text += (f'**ACS-HAR的Macro-F1为{records[2]["macro_f1"]*100:.2f}%，'
         f'固定20轮监督对照为{records[1]["macro_f1"]*100:.2f}%，相差{delta*100:+.2f}个百分点。**\n\n')
text += ('本次使用4080服务器八月四人冻结数据。留出甲测试，乙、丙、丁训练；每人只保留25%的居中连续标签块，'
         '其余源人员信号供半监督使用。seed固定42，100 Hz六轴输入，每窗400点；输出每个采样点的四相位。\n\n'
         '## 1. 三组结果\n\n'
         '| 训练方式 | 最终轮数 | 更新步数 | Macro-F1 | Balanced Accuracy | Segmental F1@25 |\n'
         '|---|---:|---:|---:|---:|---:|\n')
cn = ['原监督组：内层选轮数', '补充监督组：固定同等轮数', 'ACS-HAR：内层选轮数']
for label, r in zip(cn, table):
    text += f'| {label} | {r["refit_epochs"]} | {r["updates"]} | {r["macro_f1"]*100:.2f}% | {r["balanced_accuracy"]*100:.2f}% | {r["f1_at_25"]:.2f}% |\n'
text += '\n![三组指标和四阶段F1](figures/matched_budget_comparison.png)\n\n'
text += '## 2. 分阶段表现\n\n| 阶段 | 固定20轮监督 F1 | ACS-HAR F1 | 差值（百分点） |\n|---|---:|---:|---:|\n'
for phase, label in zip(phases, ['入水', '拉桨', '出水', '回桨']):
    x, y = (r['per_class'][phase]['f1'] for r in records[1:])
    text += f'| {label} | {100*x:.2f}% | {100*y:.2f}% | {100*(y-x):+.2f} |\n'
text += '\n![固定前12秒逐点预测](figures/matched_prediction_timeline.png)\n\n'
text += ('## 3. 为什么补跑监督对照\n\n'
         '原监督组三个内层最佳轮数是1、1、20，中位数为1；ACS-HAR为1、20、20，中位数为20。'
         '原监督组最后只预测出水，说明短程验证与早停让它停在尚未学好的状态。'
         '两组都用0.999的模型权重EMA，监督组只更新36步，此时EMA中初始权重的系数仍约96.46%。'
         '训练损失下降而两折验证Macro-F1连续不变，是本次日志里可见的现象。\n\n'
         '因此原两组完成后，追加固定20轮监督诊断。它复用原训练函数，保持初始化、归一化、标签顺序、增强、'
         '学习率计划和每轮曝光一致；两组最终均720次更新、每轮283次有标签窗口曝光。'
         '补充组轮数直接固定为原20轮上限，不再搜索其他参数。它在查看原结果后追加，单独保存配置和运行记录。\n\n'
         '## 4. 本次实现了哪些方法\n\n'
         '使用原作者PConv＋双向GRU骨干、弱/强增强、一致性损失、全局与逐类EMA动态门槛，以及作者代码形式的focal项。'
         '弱增强缩放幅值；强增强同时改变幅值和局部时间速度。时间扭曲时，弱视图的伪标签概率随同一映射移动，'
         '使每个采样点的监督位置对齐。Lu权重1、focal权重0.05。\n\n'
         '论文输出整窗活动，本任务输出逐点相位；实现移除末端时间平均池化，将97个时间位置恢复至400点。'
         '训练用AdamW、lr=1e-4、weight decay=3e-4、FP32和确定性算法；前向、反向和检查点恢复检查通过。\n\n'
         '## 5. 怎么理解结果\n\n')
text += (f'在这个留人折、25%标签、20轮预算下，加入无标签一致性训练使Macro-F1变化{delta*100:+.2f}个百分点。'
         '分阶段表显示收益或下降具体发生在哪个动作。下一步应固定训练与EMA/早停规则，再做四个留人折和多个种子，'
         '判断方向是否稳定。本次结果记录为单折可行性测试，不并入已有四人全标签论文主表。\n\n'
         '## 6. 文件与核验\n\n'
         '- `all_runs.csv`：三组自动生成结果，含数据版本、协议、seed、run_id和指标口径。\n'
         '- `audit.json`：保存预测重算、相同测试支持、源代码快照和同等更新步数核验。\n'
         '- `figures/data/`：绘图原始指标；各run保留逐轮真实损失、逐点概率、嵌入、优化器/RNG和模型检查点。\n'
         '- 原两组模型选择在两组内层均结束后冻结，再访问外层评分；补充监督组的追加时点单独记录。\n')
(out / 'report.md').write_text(text)
print(json.dumps(dict(status='PASS', output=str(out), macro_f1_delta=delta, control_macro_f1=records[1]['macro_f1'])))
