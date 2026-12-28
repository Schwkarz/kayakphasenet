#!/usr/bin/env python3
"""Aggregate the complete four-person, three-seed label-budget experiment."""
import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path('/mnt/kayak-lab/SLIP/kayak')
sys.path.insert(0, str(ROOT / 'src/main/common_four_deterministic'))
from common_four import metrics

EXPERIMENTS = ['E0', 'E2', 'APRETRAIN']
FRACTIONS = [.25, .5, 1.]
SEEDS = [42, 43, 44]
PEOPLE = ['甲', '乙', '丙', '丁']


def write_csv(path, rows):
    keys = list(dict.fromkeys(key for row in rows for key in row))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def mean_sd(values):
    return float(statistics.mean(values)), float(statistics.stdev(values)) if len(values) > 1 else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--schedule', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    schedule = json.loads(args.schedule.read_text())
    assert schedule['status'] == 'completed'
    assert len(schedule['completed']) == 108
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / 'figures').mkdir()
    (args.output / 'figures/data').mkdir(parents=True)

    rows = []
    prediction_index = {}
    for entry in schedule['completed']:
        assert entry['status'] == 'completed' and entry['audit_exit_code'] == 0
        run = ROOT / 'runs' / entry['run_id']
        result = json.loads((run / 'metrics.json').read_text())
        audit = json.loads((run / 'artifacts/audit.json').read_text())
        temporal = json.loads((run / 'artifacts/temporal_metrics.json').read_text())
        assert audit['status'] == 'passed'
        assert temporal['version'] == 'kayak-temporal-metrics-v2-20260914'
        key = (result['experiment'], result['label_fraction'], result['seed'], result['test_athlete'])
        assert key not in prediction_index
        prediction_index[key] = run / 'predictions/test_predictions.npz'
        rows.append(dict(
            run_id=result['run_id'], experiment=result['experiment'],
            fraction=result['label_fraction'], seed=result['seed'],
            test_athlete=result['test_athlete'], macro_f1=result['macro_f1'],
            micro_f1=result['micro_f1'], accuracy=result['accuracy'],
            balanced_accuracy=result['balanced_accuracy'], weighted_f1=result['weighted_f1'],
            segmental_f1_at_10=temporal['segmental']['f1_at_10']['f1'],
            segmental_f1_at_25=temporal['segmental']['f1_at_25']['f1'],
            segmental_f1_at_50=temporal['segmental']['f1_at_50']['f1'],
            edit_score=temporal['edit_score'],
            boundary_f1_at_200ms=temporal['boundary']['at_200ms']['f1'],
            illegal_transition_rate=temporal['structure']['illegal_transition_rate'],
            selected_epoch=result['selected_epoch'],
            best_val_macro_f1=result['best_val_macro_f1'], support=result['support'],
            elapsed_seconds=result['elapsed_seconds'], peak_gpu_memory_mb=result['peak_gpu_memory_mb'],
            protocol_sha256=audit['protocol_sha256'], checkpoint=result['checkpoint'],
        ))

    expected = {(e, f, seed, person) for e in EXPERIMENTS for f in FRACTIONS
                for seed in SEEDS for person in PEOPLE}
    assert set(prediction_index) == expected

    grouped = defaultdict(list)
    for row in rows:
        grouped[(row['experiment'], row['fraction'], row['seed'])].append(row)
    seed_rows = []
    for (experiment, fraction, seed), items in sorted(grouped.items()):
        assert {x['test_athlete'] for x in items} == set(PEOPLE)
        labels, predictions = [], []
        for person in PEOPLE:
            with np.load(prediction_index[(experiment, fraction, seed, person)]) as data:
                labels.append(data['labels'])
                predictions.append(data['predictions'])
        pooled = metrics(np.concatenate(labels), np.concatenate(predictions))
        seed_rows.append(dict(
            experiment=experiment, fraction=fraction, seed=seed,
            subject_equal_macro_f1=statistics.mean(x['macro_f1'] for x in items),
            subject_macro_f1_sd=statistics.stdev(x['macro_f1'] for x in items),
            pooled_micro_f1=pooled['micro_f1'], pooled_accuracy=pooled['accuracy'],
            pooled_balanced_accuracy=pooled['balanced_accuracy'],
            subject_equal_segmental_f1_at_25=statistics.mean(x['segmental_f1_at_25'] for x in items),
            subject_equal_edit_score=statistics.mean(x['edit_score'] for x in items),
            subject_equal_boundary_f1_at_200ms=statistics.mean(x['boundary_f1_at_200ms'] for x in items),
        ))

    group_rows = []
    for experiment in EXPERIMENTS:
        for fraction in FRACTIONS:
            items = [x for x in seed_rows if x['experiment'] == experiment and x['fraction'] == fraction]
            assert len(items) == 3
            row = dict(experiment=experiment, fraction=fraction, seeds=3, outer_people=4)
            for key in ['subject_equal_macro_f1', 'pooled_micro_f1', 'pooled_accuracy',
                        'pooled_balanced_accuracy', 'subject_equal_segmental_f1_at_25',
                        'subject_equal_edit_score', 'subject_equal_boundary_f1_at_200ms']:
                mean, sd = mean_sd([x[key] for x in items])
                row[key + '_mean'] = mean
                row[key + '_seed_sd'] = sd
            group_rows.append(row)

    subject_rows = []
    for experiment in EXPERIMENTS:
        for fraction in FRACTIONS:
            for person in PEOPLE:
                items = [x for x in rows if x['experiment'] == experiment and
                         x['fraction'] == fraction and x['test_athlete'] == person]
                assert len(items) == 3
                mean, sd = mean_sd([x['macro_f1'] for x in items])
                subject_rows.append(dict(experiment=experiment, fraction=fraction,
                                         test_athlete=person, seeds=3,
                                         macro_f1_mean=mean, macro_f1_seed_sd=sd))

    row_index = {(x['experiment'], x['fraction'], x['seed'], x['test_athlete']): x for x in rows}
    comparisons = [
        ('E2_minus_E0_same_fraction', 'E2', None, 'E0', None),
        ('E2_minus_APRETRAIN_same_fraction', 'E2', None, 'APRETRAIN', None),
        ('E2_25_minus_E0_100', 'E2', .25, 'E0', 1.),
        ('E2_50_minus_E0_100', 'E2', .5, 'E0', 1.),
    ]
    paired_rows = []
    paired_summary = []
    for name, left_model, left_fixed, right_model, right_fixed in comparisons:
        fractions = FRACTIONS if left_fixed is None else [left_fixed]
        for fraction in fractions:
            left_fraction = fraction if left_fixed is None else left_fixed
            right_fraction = fraction if right_fixed is None else right_fixed
            values = []
            seed_means = []
            for seed in SEEDS:
                current = []
                for person in PEOPLE:
                    left = row_index[(left_model, left_fraction, seed, person)]['macro_f1']
                    right = row_index[(right_model, right_fraction, seed, person)]['macro_f1']
                    delta = left - right
                    current.append(delta)
                    values.append(delta)
                    paired_rows.append(dict(
                        comparison=name, left_model=left_model, left_fraction=left_fraction,
                        right_model=right_model, right_fraction=right_fraction,
                        seed=seed, test_athlete=person, left_macro_f1=left,
                        right_macro_f1=right, delta_macro_f1=delta,
                    ))
                seed_means.append(statistics.mean(current))
            mean, _ = mean_sd(values)
            seed_mean, seed_sd = mean_sd(seed_means)
            paired_summary.append(dict(
                comparison=name, left_fraction=left_fraction, right_fraction=right_fraction,
                pairs=len(values), paired_delta_mean=mean,
                seed_subject_mean_delta=seed_mean, seed_mean_delta_sd=seed_sd,
                positive_pairs=sum(value > 0 for value in values),
                negative_pairs=sum(value < 0 for value in values), ties=sum(value == 0 for value in values),
            ))

    aulc_rows = []
    for experiment in EXPERIMENTS:
        for seed in SEEDS:
            points = sorted((x['fraction'], x['subject_equal_macro_f1']) for x in seed_rows
                            if x['experiment'] == experiment and x['seed'] == seed)
            area = float(np.trapz([y for _, y in points], [x for x, _ in points]) / .75)
            aulc_rows.append(dict(experiment=experiment, seed=seed,
                                  normalized_label_efficiency_auc=area))
    aulc_summary = []
    for experiment in EXPERIMENTS:
        values = [x['normalized_label_efficiency_auc'] for x in aulc_rows if x['experiment'] == experiment]
        mean, sd = mean_sd(values)
        aulc_summary.append(dict(experiment=experiment,
                                 normalized_label_efficiency_auc_mean=mean,
                                 normalized_label_efficiency_auc_seed_sd=sd))

    style = {'E0': ('#4c78a8', 'o', 'E0 Raw IMU'),
             'E2': ('#e45756', 's', 'E2 Pretrained SLIP'),
             'APRETRAIN': ('#72b7b2', '^', 'Random-frozen control')}
    figure_rows = []
    fig, axis = plt.subplots(figsize=(6.2, 4.2))
    for experiment in EXPERIMENTS:
        items = sorted([x for x in group_rows if x['experiment'] == experiment],
                       key=lambda x: x['fraction'])
        xx = [x['fraction'] * 100 for x in items]
        yy = [x['subject_equal_macro_f1_mean'] * 100 for x in items]
        error = [x['subject_equal_macro_f1_seed_sd'] * 100 for x in items]
        color, marker, label = style[experiment]
        axis.errorbar(xx, yy, yerr=error, color=color, marker=marker, linewidth=2,
                      capsize=3, label=label)
        for x, y, err in zip(xx, yy, error):
            figure_rows.append(dict(experiment=experiment, label_fraction_percent=x,
                                    macro_f1_percent=y, seed_sd_percent=err))
    axis.set_xlabel('Visible training/development labels (%)')
    axis.set_ylabel('Subject-equal Macro-F1 (%)')
    axis.set_xticks([25, 50, 100])
    axis.grid(axis='y', alpha=.25)
    axis.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(args.output / 'figures/label_efficiency_curve.png', dpi=300)
    fig.savefig(args.output / 'figures/label_efficiency_curve.pdf')
    plt.close(fig)

    write_csv(args.output / 'per_run_results.csv', rows)
    write_csv(args.output / 'per_seed_results.csv', seed_rows)
    write_csv(args.output / 'main_results.csv', group_rows)
    write_csv(args.output / 'per_subject_results.csv', subject_rows)
    write_csv(args.output / 'paired_results.csv', paired_rows)
    write_csv(args.output / 'paired_summary.csv', paired_summary)
    write_csv(args.output / 'label_efficiency_auc.csv', aulc_rows)
    write_csv(args.output / 'label_efficiency_auc_summary.csv', aulc_summary)
    write_csv(args.output / 'figures/data/label_efficiency_curve.csv', figure_rows)
    payload = dict(
        status='completed', scope='four-person gold cohort', protocol='label-budget-v1-20260914',
        schedule=str(args.schedule), runs=len(rows), july_used=False,
        aggregation=('Macro-F1 is averaged equally across the four outer subjects within each seed; '
                     'reported uncertainty is sample SD across three model seeds.'),
        main_results=group_rows, paired_summary=paired_summary,
        label_efficiency_auc=aulc_summary,
        limitation=('One centered nested label block per person; seed SD does not measure uncertainty '
                    'from label-block selection or population sampling.'),
    )
    (args.output / 'summary.json').write_text(json.dumps(payload, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(dict(status='completed', runs=len(rows), output=str(args.output)), ensure_ascii=False))


if __name__ == '__main__':
    main()
