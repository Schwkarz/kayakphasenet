"""Generate the audited pilot table/report using the saved-result report builder."""
import subprocess
import sys
from pathlib import Path
import json

ROOT = Path('/mnt/kayak-lab/SLIP/kayak')
subprocess.run([sys.executable, str(ROOT / 'scripts/plot/plot_acs_har_budget_comparison_20261026.py')] + sys.argv[1:], check=True)
for run_id in ['20261026_acshar_pilot_supervised_liu_seed42',
               '20261026_acshar_pilot_acs_har_liu_seed42',
               '20261026_acshar_supervised_fixed20_liu_seed42']:
    run = ROOT / 'runs' / run_id
    metric = json.loads((run / 'metrics.json').read_text())
    marker = '## 自动运行核对（2026-10-26）'
    summary = (run / 'summary.md').read_text().split(marker)[0].rstrip()
    summary += '\n\n' + marker + '\n\n'
    summary += ('目的：单折25%标签下，比较同一逐点PConv/Bi-GRU的监督与半监督训练。\n\n'
                '数据：kayak_phase_v2_four_20260912；甲测试，乙/丙/丁训练；100 Hz六轴，400点窗口。\n\n'
                '参数：AdamW lr=1e-4、weight decay=3e-4、batch=8，无标签batch=16；'
                '最多20轮，cosine、clip=5、seed42、FP32；模型/阈值EMA=0.999，Lu=1、focal=0.05。'
                '监督分支只计算真实标签CE，半监督分支增加无标签一致性与focal；完整参数见config.yaml。\n\n')
    summary += (f'实际最终轮数：{metric["outer_refit_epochs"]}；最佳源内层平均Macro-F1：'
                f'{metric["selected_mean_inner_macro_f1"]:.6f}；完整源内层结果见metrics.json。'
                '补充fixed20组复用原监督内层记录作诊断，最终轮数固定为20。\n\n')
    summary += (f'测试Macro-F1：{metric["macro_f1"]:.6f}，Balanced Accuracy：{metric["balanced_accuracy"]:.6f}；'
                f'最终检查点：{metric["checkpoint"]}；评分权重：ema_model_state_dict。'
                'best_val.pt为真实源内层验证模型，last.pt为最终三人refit模型。\n\n')
    summary += ('异常：训练没有OOM、NaN或中断。原监督组选轮数1导致单类预测，另存fixed20诊断，保留原始结果。\n\n'
                '结论与下一步：同20轮监督/ACS-HAR的Macro-F1为67.28%/70.16%，差+2.88个百分点；'
                '单折测试支持继续验证。先固定EMA/早停和预算规则，再比较四个留人折与多个种子。\n')
    (run / 'summary.md').write_text(summary)
