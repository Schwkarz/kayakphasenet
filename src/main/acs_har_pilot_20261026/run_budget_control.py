"""Fixed-budget supervised diagnostic; original paired runs remain immutable."""
import argparse
import json
import shutil
import time
import traceback

import numpy as np
import torch
import yaml

import run_pilot as p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--output', required=True, type=p.Path)
    args = ap.parse_args()
    policy_path = p.ROOT / 'configs/acs_har_pilot_20261026/budget_control.yaml'
    policy = yaml.safe_load(policy_path.read_text())
    assert policy['status'] == 'frozen_before_control_training' and policy['epochs'] == 20
    assert torch.cuda.is_available()
    torch.cuda.set_device(0)
    torch.cuda.set_per_process_memory_fraction(p.P['gpu_allocator_limit_mb'] * 2**20 /
                                               torch.cuda.get_device_properties(0).total_memory)
    p.helper.set_determinism(42)
    manifest = p.common.manifest()
    rows = {r['athlete_id']: r for r in manifest['sessions']}
    people = [n for n in p.common.INCLUDED if n != p.P['outer_test']]
    data = {n: p.source_data(rows[n]) for n in people}
    original = p.ROOT / 'runs' / policy['original_supervised']
    ssl = json.loads((p.ROOT / 'runs' / policy['comparison_target'] / 'metrics.json').read_text())
    inner = json.loads((original / 'artifacts/inner_results.json').read_text())
    out = args.output
    arm = policy['training_arm']
    p.snapshot(out, dict(p.P, arm=arm, supplementary_policy=policy))
    shutil.copy2(policy_path, out / 'artifacts/budget_control.yaml')
    p.dump(out / 'artifacts/supplementary_policy_hash.json', dict(path=str(policy_path), sha256=p.common.sha(policy_path)))
    p.dump(out / 'artifacts/data_contract.json', {n: d['record'] for n, d in data.items()})
    p.dump(out / 'artifacts/reused_source_inner_results.json', inner)
    p.dump(out / 'artifacts/selection_frozen_before_control_test.json', policy)
    p.registry(out, arm, 'running')
    started = time.time()
    try:
        history = []
        model, mean, std, refit = p.fit(out, arm, people, None, data, rows, policy['epochs'], history, 'outer_refit')
        assert refit['initial_state_sha256'] == ssl['refit']['initial_state_sha256']
        assert refit['exposures_per_epoch'] == ssl['refit']['exposures_per_epoch']
        assert refit['steps'] == ssl['refit']['steps']
        # best_val belongs to the original, genuine supervised source-only inner fit.
        shutil.copy2(original / 'checkpoints/best_val.pt', out / 'checkpoints/best_val.pt')
        for name in ['last.pt', 'outer_best.pt']:
            checkpoint = torch.load(out / 'checkpoints' / name, map_location='cpu', weights_only=False)
            checkpoint['supplementary_policy'] = policy
            torch.save(checkpoint, out / 'checkpoints' / name)
        result = p.evaluate_outer(out, arm, model, mean, std, rows, inner, refit, history, started)
        result.update(protocol=policy['protocol_version'], supplementary_policy=policy,
                      source_inner_role='reused_original_supervised_diagnostics_not_selection',
                      original_selected_refit_epochs=1, fixed_control_epochs=policy['epochs'],
                      elapsed_seconds=refit['elapsed_seconds'])
        p.dump(out / 'metrics.json', result)
        (out / 'summary.md').write_text(
            '# 固定20轮监督诊断对照\n\n'
            '原配对实验完成后追加；轮数固定为原协议20轮上限，与ACS-HAR最终refit预算一致。\n'
            '初始化、标签数据/顺序、增强、归一化、优化器、调度器和EMA均复用原训练函数。\n'
            '本run没有重新做内层搜索；artifacts中的内层记录来自原监督run，仅用于说明早停现象。\n'
            f'\nMacro-F1：{result["macro_f1"]:.6f}；Balanced Accuracy：{result["balanced_accuracy"]:.6f}；'
            f'Segmental F1@25：{result["temporal"]["segmental"]["f1_at_25"]["f1"]:.4f}。\n'
            f'\n总更新步数：{refit["steps"]}，与ACS-HAR refit相同；使用最后一轮EMA权重。\n')
        p.say(out, dict(event='matched_budget_control_complete', macro_f1=result['macro_f1']))
    except Exception as exc:
        p.dump(out / 'failure.json', dict(status='failed', error=str(exc), traceback=traceback.format_exc()))
        (out / 'summary.md').write_text('# 补充对照失败\n\n' + traceback.format_exc())
        p.registry(out, arm, 'failed')
        raise


if __name__ == '__main__':
    main()
