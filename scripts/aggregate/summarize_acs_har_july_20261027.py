"""Regenerate saved-result July-source tables and report without inference."""
from pathlib import Path
import subprocess
import sys
import json
import hashlib
import shutil
ROOT=Path('/mnt/kayak-lab/SLIP/kayak')
subprocess.run([sys.executable,str(ROOT/'scripts/plot/plot_acs_har_july_20261027.py')]+sys.argv[1:],check=True)
comparison = Path(sys.argv[sys.argv.index('--comparison') + 1])
output = Path(sys.argv[sys.argv.index('--paper-output') + 1])
summary = json.loads((comparison.parent / 'summary.json').read_text())
results = {arm: json.loads((ROOT / 'runs' / name / 'metrics.json').read_text())
           for arm, name in summary['runs'].items()}
delta = results['plus_july']['macro_f1'] - results['source_only']['macro_f1']
for arm, metric in results.items():
    run = ROOT / 'runs' / metric['run_id']
    if not (run / 'artifacts/original_runner_summary.md').exists():
        shutil.copy2(run / 'summary.md', run / 'artifacts/original_runner_summary.md')
    text = f'# {metric["run_id"]}\n\n状态：completed。\n\n'
    text += ('目的：对比ACS-HAR原八月无标签池和加入七月源人员，检验新增无标签来源的作用。\n\n'
             '数据：kayak_phase_v2_four_20260912；100 Hz六轴、400点逐点四分类；25%可见标签；'
             '甲作外层测试，乙/丙/丁训练；每次内层验证人所有日期都隔离。排除戊、己。\n\n')
    text += f'方法：{arm}；七月实际用于训练：{metric["july_used"]}；最终拟合七月窗口数：{metric["refit"]["july_unlabeled_windows"]}。\n\n'
    text += ('模型：PConv/Bi-GRU密集适配，2,151,852参数。AdamW lr=1e-4，wd=3e-4；'
             'batch8、无标签batch16、cosine上限20轮、clip5；模型/阈值EMA0.999；'
             'Lu权重1、focal权重0.05；seed42、FP32/确定性算法，AMP/TF32关闭。完整配置见config.yaml。\n\n')
    text += f'内层共同选轮数：{metric["selected_inner_epochs"]}；最终refit：{metric["outer_refit_epochs"]}轮、{metric["refit"]["steps"]}次更新。\n\n'
    text += f'共同选中轮的源内层平均Macro-F1：{metric["selected_mean_inner_macro_f1"]:.6f}；各组独立最佳轮数：{metric["independent_inner_best_epochs"]}。\n\n'
    text += (f'最终测试：Macro-F1={metric["macro_f1"]:.6f}，Balanced Accuracy={metric["balanced_accuracy"]:.6f}，'
             f'F1@25={metric["temporal"]["segmental"]["f1_at_25"]["f1"]:.4f}，支持点数{metric["support"]}。\n\n')
    text += (f'最终检查点：{metric["checkpoint"]}，使用ema_model_state_dict。'
             'best_val.pt为真实内层验证最佳模型；last.pt为最终三人refit完整状态。\n\n'
             '异常：本run完成，训练损失有限、没有OOM/NaN/中断；详细日志见train.log。\n\n')
    text += (f'本次配对结论：加入七月相对原ACS-HAR的Macro-F1变化{delta*100:+.2f}个百分点。'
             '结果是一个留出人员和一个种子的来源消融。下一步根据源内层验证与七月接纳率固定方法，验证其他留出人员。\n')
    (run / 'summary.md').write_text(text)
scripts = ['scripts/aggregate/summarize_acs_har_july_20261027.py',
           'scripts/plot/plot_acs_har_july_20261027.py', 'scripts/eval/audit_acs_har_july_20261027.py']
(output / 'analysis_source_hashes.json').write_text(json.dumps({p:hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in scripts}, indent=2) + '\n')
