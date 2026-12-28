"""Paired ACS-HAR source-only versus July-source experiment with frozen person isolation."""
from __future__ import annotations

import argparse
import copy
import csv
import datetime as dt
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import yaml

ROOT = Path('/mnt/kayak-lab/SLIP/kayak')
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'src/main/external_baselines_20260916'))
import run_cnn_lstm_four as helper
sys.path.insert(0, str(ROOT / 'src/main/acs_har_pilot_20261026'))
from july_data import build as build_july
from model import DenseACSHAR
from method import ConfidenceState, scaling, strong_view, warp_probabilities, unsupervised_losses

common = helper.common
PROTOCOL = ROOT / 'configs/acs_har_july_20261027/protocol.yaml'
TEMPORAL = ROOT / 'scripts/eval/temporal_segmentation_metrics_20260913.py'
P = yaml.safe_load(PROTOCOL.read_text())
dump = helper.dump_json


def say(out, value):
    line = json.dumps(value, ensure_ascii=False, default=helper.json_default)
    print(line, flush=True)
    if out is not None:
        with (out / 'train.log').open('a') as f:
            f.write(line + '\n')


def registry(out, arm, status, metrics=None):
    path = ROOT / 'experiments/experiment_registry.csv'
    with path.open('a+', newline='') as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.seek(0)
        fields = next(csv.reader(f))
        row = dict(run_id=out.name, date=dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).isoformat(),
                   experiment='ACS_HAR_JULY_V1_' + arm, dataset=P['dataset'], model='PConv_BiGRU_dense',
                   seed=42, git_commit='NO_COMMIT', status=status,
                   best_val_metric=(metrics or {}).get('selected_mean_inner_macro_f1', ''),
                   test_metric=(metrics or {}).get('macro_f1', ''),
                   checkpoint=str(out / 'checkpoints/last.pt') if status == 'completed' else '',
                   notes='append-only event; outer=liu; labels=25%; paired source ablation; july=' + str(arm == 'plus_july') + '; ' + status)
        f.seek(0, os.SEEK_END)
        csv.DictWriter(f, fieldnames=fields).writerow({k: row.get(k, '') for k in fields})
        f.flush()
        os.fsync(f.fileno())


def snapshot(out, config):
    out.mkdir(parents=True, exist_ok=False)
    for name in ['checkpoints', 'predictions', 'figures/data', 'artifacts/code_snapshot']:
        (out / name).mkdir(parents=True)
    helper.set_determinism(42)
    env = helper.capture_environment(out)
    (out / 'environment.txt').write_text(json.dumps(env, ensure_ascii=False, indent=2) + '\n')
    (out / 'command.txt').write_text(sys.executable + ' ' + ' '.join(sys.argv) + '\n')
    (out / 'config.yaml').write_text(yaml.safe_dump(config, allow_unicode=True, sort_keys=False))
    files = list(HERE.glob('*.py')) + list(HERE.glob('*.md')) + [PROTOCOL,
        ROOT / 'scripts/train/launch_acs_har_july_20261027.py',
        *[ROOT / 'src/main/acs_har_pilot_20261026' / n for n in ['model.py', 'method.py', 'upstream_backbone_port.py', 'upstream_backbone_original.py']],
        ROOT.parent / 'other/src/slip_kayak_transfer/align_video_imu.py',
        ROOT.parent / 'other/results/20260716_50m/20260716_kayak_50m_metrics.json',
        ROOT / 'configs/unlabeled_value_20261026/exclusions.json',
        ROOT / 'data/manifests/unlabeled_20261026_without_mao_qian/manifest.json',
        ROOT / 'data/manifests/unlabeled_20261026_without_mao_qian/fold_pools.json', ROOT / 'AGENTS.md',
        ROOT / 'src/main/common_four_deterministic/common_four.py',
        ROOT / 'src/main/external_baselines_20260916/run_cnn_lstm_four.py',
        ROOT / 'src/main/external_baselines_20260916/cnn_lstm_model.py', TEMPORAL,
        Path('/mnt/kayak-lab/agent.md'), ROOT / 'configs/four_deterministic_20260912/protocol.md',
        ROOT / 'src/main/e4_source_domain_semi_supervised/README.md']
    records = {}
    for i, source in enumerate(files):
        destination = out / 'artifacts/code_snapshot' / (str(i).zfill(2) + '_' + source.name)
        shutil.copy2(source, destination)
        records[str(source)] = dict(sha256=common.sha(source), snapshot=str(destination))
    dump(out / 'artifacts/source_hashes.json', records)
    dump(out / 'artifacts/data_manifest.json', common.manifest())
    return env


def source_data(row):
    with np.load(row['aligned_npz']) as z:
        imu = z['imu'].astype(np.float32)
        t = z['timestamp_ms'].copy()
        seg = z['continuous_segment_id'].copy()
        valid = z['valid_supervision'] & (z['phase_id'] > 0)
        original_y = np.where(valid, z['phase_id'] - 1, -100).astype(np.int64)
    assert np.isfinite(imu).all()
    ids = np.flatnonzero(valid)
    count = int(math.floor(len(ids) * P['label_fraction']))
    chosen = ids[(len(ids) - count) // 2:(len(ids) - count) // 2 + count]
    visible = np.zeros(len(imu), bool)
    visible[chosen] = True
    y = np.where(visible, original_y, -100)
    # Hide labels BEFORE the 95% supervision window gate.
    labeled = common.windows(imu, y, t, seg, 200)
    validation = common.windows(imu, y, t, seg, 400)
    # Unlabeled windows depend only on input continuity and visible-block exclusion.
    all_windows = common.windows(imu, np.zeros(len(imu), np.int64), t, seg, 200)
    source_indices = all_windows['start'][:, None] + np.arange(400)
    keep = ~visible[source_indices].any(1)
    unlabeled = {k: all_windows[k][keep] for k in ['x', 't', 'start']}
    assert len(unlabeled['x']) and len(labeled['x']) and len(validation['x'])
    assert not visible[unlabeled['start'][:, None] + np.arange(400)].any()
    record = dict(person=row['athlete_id'], label_fraction=P['label_fraction'],
                  visible_points=int(visible.sum()), first_visible=int(chosen[0]), last_visible=int(chosen[-1]),
                  labeled_windows=len(labeled['x']), validation_windows=len(validation['x']),
                  unlabeled_windows=len(unlabeled['x']), full_input_windows=len(all_windows['x']),
                  visible_class_counts=np.bincount(y[y >= 0], minlength=4).tolist(),
                  unlabeled_uses_phase_values=False, labeled_gate_after_hiding=True,
                  unlabeled_visible_point_overlap=0)
    return dict(labeled=labeled, validation=validation, unlabeled=unlabeled, record=record)


def concatenate(data, people, role, key):
    return np.concatenate([data[p][role][key] for p in people])


@torch.no_grad()
def predict(model, x, y, mean, std, device, embeddings=False):
    model.eval()
    probabilities, features = [], []
    loss, count = 0., 0
    for start in range(0, len(x), 8):
        xb = torch.as_tensor(helper.normalize(x[start:start + 8], mean, std), device=device)
        yb = torch.as_tensor(y[start:start + 8], device=device)
        encoded = model.encode(xb)
        logits = model.backbone.head(encoded)
        loss += float(F.cross_entropy(logits.reshape(-1, 4), yb.reshape(-1),
                                     ignore_index=-100, reduction='sum'))
        count += int((yb >= 0).sum())
        probabilities.append(logits.softmax(-1).cpu().numpy())
        if embeddings:
            features.append(encoded.cpu().numpy())
    return np.concatenate(probabilities), loss / count, np.concatenate(features) if features else None


def update_ema(ema, model):
    with torch.no_grad():
        for old, new in zip(ema.parameters(), model.parameters()):
            old.mul_(P['model_weight_ema']).add_(new, alpha=1 - P['model_weight_ema'])
        for old, new in zip(ema.buffers(), model.buffers()):
            old.copy_(new)


def fit(out, arm, train_people, val_person, data, rows, epochs, history, stage):
    assert P['outer_test'] not in train_people and P['outer_test'] != val_person
    fit_seed = 42 if val_person is None else 42000 + common.INCLUDED.index(val_person)
    helper.set_determinism(fit_seed)
    mean, std, normalization = helper.fit_normalization([rows[p] for p in train_people])
    x = helper.normalize(concatenate(data, train_people, 'labeled', 'x'), mean, std)
    y = concatenate(data, train_people, 'labeled', 'y')
    u = helper.normalize(concatenate(data, train_people, 'unlabeled', 'x'), mean, std)
    july = helper.normalize(concatenate(data, train_people, 'july_unlabeled', 'x'), mean, std)
    assert not set(train_people) & {'甲', '戊', '己', val_person}
    july_records = [data[p]['july_record'] for p in train_people] if arm == 'plus_july' else []
    label_hasher = hashlib.sha256()
    counts, weights = helper.class_weights(y)
    weight = torch.as_tensor(weights, device='cuda:0')
    model = DenseACSHAR().cuda()
    initial_hash = hashlib.sha256(b''.join(v.detach().cpu().numpy().tobytes()
                                           for v in model.state_dict().values())).hexdigest()
    ema = copy.deepcopy(model).eval()
    state = ConfidenceState('cuda:0', P['threshold_ema'])
    opt = torch.optim.AdamW(model.parameters(), lr=P['learning_rate'], weight_decay=P['weight_decay'])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=P['max_epochs'])
    order_rng = np.random.default_rng(fit_seed)
    label_rng = np.random.default_rng(fit_seed + 100000)
    unlabeled_rng = np.random.default_rng(fit_seed + 200000)
    july_rng = np.random.default_rng(fit_seed + 300000)
    exposures = sum(data[p]['record']['full_input_windows'] for p in train_people)
    assert len(x) <= exposures and (counts > 0).all()
    tag = 'outer' if val_person is None else 'inner_' + rows[val_person]['slug']
    checkpoint = out / 'checkpoints' / (tag + '_best.pt')
    last_path = out / 'checkpoints' / ('last.pt' if val_person is None else tag + '_last.pt')
    best_metric, best_epoch, stale, step = -1., 0, 0, 0
    started = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        order = np.concatenate([order_rng.permutation(len(x)) for _ in range(math.ceil(exposures / len(x)))])[:exposures]
        values = []
        accepted = total_u = accepted_source = total_source = accepted_july = total_july = 0
        for start in range(0, exposures, P['batch_size']):
            idx = order[start:start + P['batch_size']]
            labeled_view = scaling(x[idx], label_rng)
            label_hasher.update(labeled_view.tobytes())
            xb = torch.as_tensor(labeled_view, device='cuda:0')
            yb = torch.as_tensor(y[idx], device='cuda:0')
            opt.zero_grad(set_to_none=True)
            if arm in P['arms']:
                ui = unlabeled_rng.integers(len(u), size=P['unlabeled_batch_size'])
                u_batch = u[ui].copy()
                if arm == 'plus_july':
                    u_batch[8:] = july[july_rng.integers(len(july), size=8)]
                weak = scaling(u_batch, unlabeled_rng)
                strong, mapping = strong_view(u_batch, unlabeled_rng)
                joined = torch.cat([xb, torch.as_tensor(weak, device='cuda:0'),
                                    torch.as_tensor(strong, device='cuda:0')])
                logits = model(joined)
                supervised_logits = logits[:len(xb)]
                weak_logits, strong_logits = logits[len(xb):].chunk(2)
                weak_probability = weak_logits.detach().softmax(1).transpose(1, 2)
                state.update(weak_probability)
                aligned = warp_probabilities(weak_probability, mapping)
                lu, li, mask, _ = unsupervised_losses(strong_logits, aligned, state)
                accepted += int(mask.sum())
                total_u += mask.numel()
                source_mask = mask[:8] if arm == 'plus_july' else mask
                accepted_source += int(source_mask.sum())
                total_source += source_mask.numel()
                if arm == 'plus_july':
                    accepted_july += int(mask[8:].sum())
                    total_july += mask[8:].numel()
            else:
                supervised_logits = model(xb)
                lu = li = supervised_logits.sum() * 0.
            ls = F.cross_entropy(supervised_logits.transpose(1, 2).reshape(-1, 4),
                                 yb.reshape(-1), weight=weight, ignore_index=-100)
            loss = ls + P['consistency_weight'] * lu + P['focal_weight'] * li
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite training loss')
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), P['gradient_clip'], error_if_nonfinite=True)
            opt.step()
            update_ema(ema, model)
            step += 1
            values.append([float(loss.detach()), float(ls.detach()), float(lu.detach()), float(li.detach())])
        scheduler.step()
        validation_metrics, val_loss = {}, ''
        if val_person is not None:
            v = data[val_person]['validation']
            probs, val_loss, _ = predict(ema, v['x'], v['y'], mean, std, 'cuda:0')
            validation_metrics = common.metrics(v['y'], probs.argmax(-1))
        row = dict(stage=stage, inner_val=val_person or '', epoch=epoch, global_step=step,
                   train_loss=float(np.mean(values, 0)[0]), supervised_loss=float(np.mean(values, 0)[1]),
                   consistency_loss=float(np.mean(values, 0)[2]), focal_loss=float(np.mean(values, 0)[3]),
                   val_loss=val_loss, learning_rate=opt.param_groups[0]['lr'],
                   train_window_exposures=exposures, unique_labeled_windows=len(x),
                   unlabeled_windows=len(u), july_unlabeled_windows=len(july) if arm == 'plus_july' else 0,
                   july_window_draws=total_july // 400, source_window_draws=total_source // 400,
                   pseudo_acceptance_source=accepted_source / total_source,
                   pseudo_acceptance_july=accepted_july / total_july if total_july else '',
                   pseudo_acceptance=accepted / total_u if total_u else 0.,
                   global_threshold=float(state.global_threshold),
                   **{('threshold_' + common.NAMES[k]): float(v) for k, v in enumerate(state.thresholds())},
                   **{('val_' + k): validation_metrics.get(k, '') for k in
                      ['accuracy', 'balanced_accuracy', 'macro_f1', 'micro_f1', 'weighted_f1', 'precision', 'recall']})
        history.append(row)
        helper.write_csv(out / 'metrics.csv', history)
        helper.write_csv(out / 'figures/data/training_curve.csv', history)
        payload = dict(model_state_dict=model.state_dict(), ema_model_state_dict=ema.state_dict(),
                       optimizer_state_dict=opt.state_dict(), scheduler_state_dict=scheduler.state_dict(),
                       epoch=epoch, global_step=step, metric=validation_metrics, seed=fit_seed, config=P,
                       train_people=train_people, validation_person=val_person, arm=arm,
                       initial_state_sha256=initial_hash, normalization=dict(mean=mean, std=std),
                       class_counts=counts, class_weights=weights, confidence_state=state.state_dict(),
                       checkpoint_role='outer_refit' if val_person is None else 'inner_validation_selection',
                       rng_state=dict(python=__import__('random').getstate(), numpy=np.random.get_state(),
                                      torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state_all(),
                                      order=order_rng.bit_generator.state, label=label_rng.bit_generator.state,
                                      unlabeled=unlabeled_rng.bit_generator.state, july=july_rng.bit_generator.state),
                       july_sources=july_records, july_train_people=train_people if arm == 'plus_july' else [],
                       labeled_input_sha256=label_hasher.hexdigest())
        torch.save(payload, last_path)
        improved = val_person is None or validation_metrics['macro_f1'] > best_metric + 1e-12
        if improved:
            best_metric = validation_metrics.get('macro_f1', 0.)
            best_epoch, stale = epoch, 0
            torch.save(payload, checkpoint)
        else:
            stale += 1
        say(out, dict(arm=arm, **row))
        if val_person is not None and stale >= P['patience']:
            break
    record = dict(train_people=train_people, validation_person=val_person, best_epoch=best_epoch,
                  best_macro_f1=best_metric, epochs_ran=epoch, steps=step, initial_state_sha256=initial_hash,
                  checkpoint=str(checkpoint), last_checkpoint=str(last_path),
                  normalization=normalization, class_counts=counts.tolist(), class_weights=weights.tolist(),
                  unique_labeled_windows=len(x), source_unlabeled_windows=len(u),
                  exposures_per_epoch=exposures, elapsed_seconds=time.time() - started,
                  labeled_input_sha256=label_hasher.hexdigest(), july_sources=july_records,
                  july_unlabeled_windows=len(july) if arm == 'plus_july' else 0)
    return ema, mean, std, record


def unit_checks():
    state = ConfidenceState('cuda:0')
    state.global_threshold.fill_(.8)
    state.class_mean.copy_(torch.tensor([.4, .3, .2, .1], device='cuda:0'))
    assert torch.allclose(state.thresholds(), torch.tensor([.8, .6, .4, .2], device='cuda:0'), atol=1e-6)
    q = torch.tensor([[[.9, .04, .03, .03], [.9, .04, .03, .03], [.25, .25, .25, .25], [.25, .25, .25, .25]]], device='cuda:0')
    state.class_mean.fill_(.25)
    lu, _, mask, _ = unsupervised_losses(torch.zeros((1, 4, 4), device='cuda:0'), q, state)
    assert int(mask.sum()) == 2 and abs(float(lu) - .5 * math.log(4)) < 1e-6
    empty_lu, empty_li, _, _ = unsupervised_losses(torch.zeros((1, 4, 4), device='cuda:0'), torch.full_like(q, .25), state)
    assert float(empty_lu) == float(empty_li) == 0.
    rng = np.random.default_rng(42)
    q_np = rng.dirichlet(np.ones(4), size=(2, 400)).astype(np.float32)
    x = rng.normal(size=(2, 6, 400)).astype(np.float32)
    _, mapping = strong_view(x, rng)
    aligned = warp_probabilities(torch.tensor(q_np, device='cuda:0'), mapping).cpu().numpy()
    expected = np.stack([np.stack([np.interp(mapping[i], np.arange(400), q_np[i, :, k])
                                  for k in range(4)], axis=-1) for i in range(2)])
    assert np.allclose(aligned, expected, atol=2e-6)
    return dict(threshold_formula=True, full_batch_loss_denominator=True,
                empty_mask_finite_zero=True, time_warp_target_alignment=True, gap_windows=common.gap_test())


def preflight(out, data):
    env = snapshot(out, dict(P, action='GPU_preflight'))
    torch.cuda.reset_peak_memory_stats()
    tests = unit_checks()
    helper.set_determinism(42)
    model = DenseACSHAR().cuda().eval()
    probe_batch = P['batch_size'] + 2 * P['unlabeled_batch_size']
    x = torch.randn(probe_batch, 6, 400, device='cuda:0')
    with torch.no_grad():
        a = model(x)
        torch.manual_seed(777)
        b = model(x)
    assert a.shape == (probe_batch, 4, 400) and torch.equal(a, b)
    initial = copy.deepcopy(model.state_dict())
    gradients = []
    duration = []
    for _ in range(2):
        model.load_state_dict(initial)
        model.train()
        model.zero_grad(set_to_none=True)
        started = time.time()
        logits = model(x)
        F.cross_entropy(logits.transpose(1, 2).reshape(-1, 4), torch.arange(probe_batch * 400, device='cuda:0') % 4).backward()
        torch.cuda.synchronize()
        duration.append(time.time() - started)
        gradients.append(hashlib.sha256(b''.join(p.grad.detach().cpu().numpy().tobytes()
                                                for p in model.parameters() if p.grad is not None)).hexdigest())
    assert gradients[0] == gradients[1]
    record = dict(status='passed', tests=tests, evaluation_repeatability_exact=True,
                  backward_repeatability_exact=True, model_parameters=sum(p.numel() for p in model.parameters()),
                  step_seconds=duration, peak_memory_mb=torch.cuda.max_memory_allocated() / 2**20,
                  data_contract={p: v['record'] for p, v in data.items()}, environment=env)
    dump(out / 'metrics.json', record)
    helper.write_csv(out / 'metrics.csv', [dict(status='passed', **{k: record[k] for k in ['model_parameters', 'peak_memory_mb']})])
    payload = dict(model_state_dict=model.state_dict(), optimizer_state_dict={}, scheduler_state_dict={},
                   epoch=0, global_step=0, metric={}, config=P, seed=42, checkpoint_role='untrained_preflight')
    torch.save(payload, out / 'checkpoints/last.pt')
    shutil.copy2(out / 'checkpoints/last.pt', out / 'checkpoints/best_val.pt')
    (out / 'summary.md').write_text('# ACS-HAR GPU预检\n\n状态：通过。前向/反向重复性、动态门槛、空掩码和时间扭曲对齐检查通过。未访问外层测试标签。\n')
    say(out, record)


def evaluate_outer(out, arm, model, mean, std, rows, inner, refit, history, started):
    # Called only after BOTH arms have frozen source-only model selection.
    test = common.data_for(rows[P['outer_test']], 'eval', features=False)
    probabilities, loss, embeddings = predict(model, test['x'], test['y'], mean, std, 'cuda:0', True)
    predicted = probabilities.argmax(-1)
    metrics = common.metrics(test['y'], predicted)
    sample_ids = test['start'][:, None] + np.arange(400)
    assert np.unique(test['t']).size == test['t'].size
    path = out / 'predictions/test_predictions.npz'
    np.savez_compressed(path, y_true=test['y'], y_pred=predicted, probabilities=probabilities,
                        labels=test['y'], predictions=predicted, timestamps_ms=test['t'], timestamp_ms=test['t'],
                        window_start=test['start'], sample_ids=sample_ids, athlete_id=np.array(P['outer_test']))
    valid = test['y'] >= 0
    helper.write_csv(out / 'predictions/test_predictions.csv', [dict(
        sample_id=int(sample_ids[w, j]), subject_id=P['outer_test'], window_index=w,
        timestamp_ms=float(test['t'][w, j]), ground_truth=int(test['y'][w, j] + 1),
        prediction=int(predicted[w, j] + 1), probability=float(probabilities[w, j].max()),
        **{'prob_' + common.NAMES[k]: float(probabilities[w, j, k]) for k in range(4)},
        split='outer_test', checkpoint=str(out / 'checkpoints/last.pt'), run_id=out.name)
        for w, j in zip(*np.where(valid))])
    np.savez_compressed(out / 'artifacts/test_embeddings.npz', embeddings=embeddings[valid],
                        labels=test['y'][valid], sample_ids=sample_ids[valid], timestamps_ms=test['t'][valid])
    helper.write_csv(out / 'figures/data/confusion_matrix.csv',
                     [dict(true_class=common.NAMES[k], **dict(zip(common.NAMES, row)))
                      for k, row in enumerate(metrics['confusion_matrix'])])
    dump(out / 'figures/data/per_class_metrics.json', metrics['per_class'])
    temporal_module = common.module(TEMPORAL, 'acs_temporal_evaluator')
    temporal = temporal_module.evaluate(test['y'], predicted, test['t'])
    assert abs(temporal['point']['macro_f1'] - metrics['macro_f1']) < 1e-12
    dump(out / 'artifacts/temporal_metrics.json', temporal)
    reload = DenseACSHAR().cuda()
    saved = torch.load(out / 'checkpoints/last.pt', map_location='cuda:0', weights_only=False)
    reload.load_state_dict(saved['ema_model_state_dict'])
    probabilities2, _, _ = predict(reload, test['x'], test['y'], mean, std, 'cuda:0')
    assert np.array_equal(probabilities, probabilities2), 'Checkpoint roundtrip changed predictions'
    record = dict(status='completed', run_id=out.name, arm=arm, seed=42, test_person=P['outer_test'],
                  protocol=P['protocol_version'], label_fraction=.25, july_used=(arm == 'plus_july'),
                  selected_mean_inner_macro_f1=float(np.mean([r['paired_selected_macro_f1'] for r in inner])),
                  selected_inner_epochs=[r['paired_selected_epoch'] for r in inner],
                  independent_inner_best_epochs=[r['best_epoch'] for r in inner], outer_refit_epochs=refit['best_epoch'],
                  metrics=metrics, **metrics, temporal=temporal, test_loss=loss,
                  checkpoint=str(out / 'checkpoints/last.pt'), evaluation_weights='ema_model_state_dict',
                  checkpoint_roundtrip_exact=True,
                  elapsed_seconds=sum(r['elapsed_seconds'] for r in inner) + refit['elapsed_seconds'],
                  wall_seconds_since_run_created=time.time() - started,
                  peak_gpu_memory_mb=torch.cuda.max_memory_allocated() / 2**20,
                  inner=inner, refit=refit, model_parameters=sum(p.numel() for p in model.parameters()), july_sources=refit['july_sources'])
    dump(out / 'metrics.json', record)
    summary = (f'# {out.name}\n\n状态：完成。\n\n'
               f'- 方法：{arm}；ACS-HAR七月来源消融，25%标签，seed 42。\n'
               f'- 划分：甲作外层测试，乙/丙/丁轮流内层验证；七月使用状态：{arm == "plus_july"}。\n'
               f'- Macro-F1：{metrics["macro_f1"]:.6f}；Balanced Accuracy：{metrics["balanced_accuracy"]:.6f}。\n'
               f'- Segmental F1@25：{temporal["segmental"]["f1_at_25"]["f1"]:.4f}。\n'
               f'- 内层最佳epoch：{record["selected_inner_epochs"]}（配对共同选择）；三人refit epoch：{record["outer_refit_epochs"]}。\n'
               f'- 最终检查点：{record["checkpoint"]}，使用EMA权重测试；best_val.pt为内层检查点。\n'
               '- 运行类型：单外折、单种子、最多20 epoch的短程测试。\n'
               '- 完整参数见config.yaml；前向/反向与检查点恢复确定性已核验。\n')
    (out / 'summary.md').write_text(summary)
    (out / 'nvidia_smi_end.txt').write_text(helper.run_text(['nvidia-smi']) + '\n')
    registry(out, arm, 'completed', record)
    say(out, dict(event='outer_complete', arm=arm, macro_f1=metrics['macro_f1'],
                  f1_at_25=temporal['segmental']['f1_at_25']['f1']))
    return record


def pilot(output, data, rows):
    output.mkdir(parents=True, exist_ok=False)
    dump(output / 'july_sources.json', [d['july_record'] for d in data.values()])
    cache = output / 'data_cache'
    cache.mkdir()
    for person, d in data.items():
        np.savez_compressed(cache / (rows[person]['slug'] + '_july.npz'), **d['july_unlabeled'])
    source_people = [p for p in common.INCLUDED if p != P['outer_test']]
    run_dirs, histories, selections, refits, starts = {}, {}, {}, {}, {}
    try:
        for arm in P['arms']:
            out = ROOT / 'runs' / (output.name + '_' + arm + '_liu_seed42')
            run_dirs[arm] = out
            snapshot(out, dict(P, arm=arm, pilot_output=str(output)))
            starts[arm] = time.time()
            registry(out, arm, 'running')
            histories[arm], selections[arm] = [], []
            dump(out / 'artifacts/data_contract.json', {p: d['record'] for p, d in data.items()})
            for val in source_people:
                train = [p for p in source_people if p != val]
                model, mean, std, record = fit(out, arm, train, val, data, rows, P['max_epochs'], histories[arm], 'inner')
                selections[arm].append(record)
                dump(out / 'artifacts/inner_results.json', selections[arm])
                del model
                torch.cuda.empty_cache()
            best = max(selections[arm], key=lambda r: r['best_macro_f1'])
            shutil.copy2(best['checkpoint'], out / 'checkpoints/best_val.pt')
        paired_epochs = []
        paired_details = []
        for i, val in enumerate(source_people):
            a, b = (selections[arm][i] for arm in P['arms'])
            for key in ['initial_state_sha256', 'exposures_per_epoch', 'train_people',
                        'validation_person', 'normalization', 'labeled_input_sha256']:
                assert a[key] == b[key], key
            series = {arm: [r for r in histories[arm] if r['inner_val'] == val] for arm in P['arms']}
            assert all(len(values) == P['max_epochs'] for values in series.values())
            scores = [float(np.mean([series[arm][j]['val_macro_f1'] for arm in P['arms']]))
                      for j in range(P['max_epochs'])]
            epoch = int(np.argmax(scores)) + 1
            paired_epochs.append(epoch)
            paired_details.append(dict(validation_person=val, selected_epoch=epoch, paired_scores=scores))
            for arm in P['arms']:
                selections[arm][i]['paired_selected_epoch'] = epoch
                selections[arm][i]['paired_selected_macro_f1'] = series[arm][epoch - 1]['val_macro_f1']
                dump(run_dirs[arm] / 'artifacts/inner_results.json', selections[arm])
        refit_epochs = int(np.median(paired_epochs))
        frozen = {arm: dict(inner=records, refit_epochs=refit_epochs)
                  for arm, records in selections.items()}
        dump(output / 'paired_epoch_selection.json', dict(method=P['inner_epoch_selection'],
             paired_details=paired_details, paired_epochs=paired_epochs, common_refit_epochs=refit_epochs))
        dump(output / 'model_selection_frozen_before_test.json', frozen)
        results = []
        for arm in P['arms']:
            out = run_dirs[arm]
            model, mean, std, record = fit(out, arm, source_people, None, data, rows,
                                          frozen[arm]['refit_epochs'], histories[arm], 'outer_refit')
            refits[arm] = record
            results.append(evaluate_outer(out, arm, model, mean, std, rows, selections[arm],
                                          record, histories[arm], starts[arm]))
            del model
            torch.cuda.empty_cache()
        comparison = [dict(run_id=r['run_id'], arm=r['arm'], seed=42, test_person=P['outer_test'],
                           macro_f1=r['macro_f1'], balanced_accuracy=r['balanced_accuracy'],
                           weighted_f1=r['weighted_f1'], accuracy=r['accuracy'],
                           f1_at_25=r['temporal']['segmental']['f1_at_25']['f1'],
                           refit_epochs=r['outer_refit_epochs'], elapsed_seconds=r['elapsed_seconds'],
                           checkpoint=r['checkpoint']) for r in results]
        helper.write_csv(output / 'comparison.csv', comparison)
        delta = results[1]['macro_f1'] - results[0]['macro_f1']
        dump(output / 'summary.json', dict(status='completed', protocol=P,
            runs={r['arm']: r['run_id'] for r in results}, comparison=comparison, macro_f1_delta=delta,
            both_selections_frozen_before_test=True, matched_initialization_and_exposure=True))
        say(None, dict(event='pilot_complete', output=str(output), macro_f1_delta=delta))
    except Exception as exc:
        error = dict(status='failed', error=str(exc), traceback=traceback.format_exc())
        dump(output / 'failure.json', error)
        for arm, out in run_dirs.items():
            if out.exists() and not (out / 'metrics.json').exists():
                dump(out / 'failure.json', error)
                (out / 'summary.md').write_text('# 运行失败\n\n' + error['traceback'] + '\n')
                registry(out, arm, 'failed')
        raise


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--action', choices=['preflight', 'pilot'], required=True)
    ap.add_argument('--output', type=Path, required=True)
    args = ap.parse_args()
    assert P['status'] == 'frozen_before_results' and P['seeds'] == [42]
    if not torch.cuda.is_available():
        raise RuntimeError('GPU required by project protocol')
    torch.cuda.set_device(0)
    torch.cuda.set_per_process_memory_fraction(P['gpu_allocator_limit_mb'] * 2**20 / torch.cuda.get_device_properties(0).total_memory)
    helper.set_determinism(42)
    manifest = common.manifest()
    assert common.sha(ROOT / 'src/main/acs_har_pilot_20261026/upstream_backbone_original.py') == P['upstream_backbone_sha256']
    rows = {r['athlete_id']: r for r in manifest['sessions']}
    assert list(rows) == P['included_people']
    # No outer test NPZ is opened for label inspection or model selection.
    data = {p: source_data(rows[p]) for p in common.INCLUDED if p != P['outer_test']}
    july, july_records = build_july(ROOT, list(data))
    for person in data:
        data[person]['july_unlabeled'] = july[person]
        data[person]['july_record'] = next(r for r in july_records if r['person'] == person)
        data[person]['record']['july'] = data[person]['july_record']
    if args.action == 'preflight':
        try:
            preflight(args.output, data)
        except Exception as exc:
            if args.output.exists():
                dump(args.output / 'failure.json', dict(status='failed', error=str(exc), traceback=traceback.format_exc()))
                (args.output / 'summary.md').write_text('# GPU预检失败\n\n' + traceback.format_exc())
            raise
    else:
        pilot(args.output, data, rows)


if __name__ == '__main__':
    main()
