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
assert [r['arm'] for r in records] == ['supervised', 'acs_har']
out = args.paper_output
out.mkdir(parents=True, exist_ok=False)
(out / 'figures/data').mkdir(parents=True)
shutil.copy2(args.comparison, out / 'comparison.csv')
shutil.copy2(args.comparison.parent / 'summary.json', out / 'summary.json')
colors = ['#62758A', '#168F88']
names = ['Supervised', 'ACS-HAR']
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
    ax[0].bar_label(bars, labels=[f'{v:.3f}' for v in values], padding=3, fontsize=8)
    f1 = [metrics[i]['per_class'][k]['f1'] for k in ['entry_catch', 'pull_drive', 'exit_release', 'recovery']]
    bars = ax[1].bar(np.arange(4) + (i - .5) * .34, f1, width=.32, color=colors[i], label=names[i])
    ax[1].bar_label(bars, labels=[f'{v:.3f}' for v in f1], padding=3, fontsize=8)
ax[0].set(xticks=range(3), xticklabels=[v for _, v in indicators], ylabel='Score (0–1)', ylim=(0, 1.08))
ax[1].set(xticks=range(4), xticklabels=phases, ylabel='Per-phase F1 (0–1)', ylim=(0, 1.08))
for axis in ax:
    axis.legend(fontsize=8)
    axis.grid(axis='y', alpha=.2)
fig.suptitle('Liu held out | seed 42 | 25% visible labels | 20-epoch cap')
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
for axis, values, label, color in zip(axes, series, ['True phase'] + names, ['#343B43'] + colors):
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
delta = float(records[1]['macro_f1']) - float(records[0]['macro_f1'])
text = ('# ACS-HAR逐点适配小测试\n\n'
        '配置：甲留出测试，乙/丙/丁三内折选轮数；25%标签，seed 42，最多20 epoch。\n\n'
        '| 方法 | Macro-F1 | Balanced Accuracy | Segmental F1@25 | refit epoch |\n'
        '|---|---:|---:|---:|---:|\n')
for row in records:
    text += f'| {row["arm"]} | {float(row["macro_f1"]):.4f} | {float(row["balanced_accuracy"]):.4f} | {float(row["f1_at_25"]):.2f} | {row["refit_epochs"]} |\n'
text += f'\nACS-HAR相对监督版的Macro-F1变化：{delta * 100:+.2f}个百分点。\n\n'
text += '完整结果、逐点预测、内层选择和检查点见comparison.csv及对应run目录。测试结果用于决定是否值得进一步做完整四外折、多种子比较。\n'
(out / 'report.md').write_text(text)
print(json.dumps(dict(status='plots_complete', output=str(out), macro_f1_delta=delta)))
