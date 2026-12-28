"""Build only allowed source people's July windows without phase labels."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for part in iter(lambda: f.read(1048576), b''):
            h.update(part)
    return h.hexdigest()


def build(root, people):
    assert set(people) == {'乙', '丙', '丁'}
    manifest_path = root / 'data/manifests/unlabeled_20261026_without_mao_qian/manifest.json'
    manifest = json.loads(manifest_path.read_text())
    policy_path = root / 'configs/unlabeled_value_20261026/exclusions.json'
    assert sha(policy_path) == manifest['policy_sha256']
    assert set(manifest['policy']['excluded_person_ids']) == {'戊', '己'}
    source = root.parent / 'other/src/slip_kayak_transfer/align_video_imu.py'
    spec = importlib.util.spec_from_file_location('july_training_alignment', source)
    align = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = align
    spec.loader.exec_module(align)
    historic_path = root.parent / 'other/results/20260716_50m/20260716_kayak_50m_metrics.json'
    historic = {r['athlete_or_session']['training_stem']: r for r in json.loads(historic_path.read_text())}
    selected = [r for r in manifest['july_base_candidates'] if r['person_alias'] in people]
    assert len(selected) == 3 and {r['person_alias'] for r in selected} == set(people)
    data, records = {}, []
    expected_evaluation_counts = {'乙': 154, '丙': 149, '丁': 166}
    for entry in selected:
        person = entry['person_alias']
        path = root.parent / 'other/data' / entry['relative_path']
        assert sha(path) == entry['sha256']
        record = historic[path.stem]
        assert record['athlete_or_session']['full_name'] == entry['athlete']
        watch = align.read_watch_jsonl(path, 100.)
        active = np.zeros(len(watch.imu), bool)
        base = float(watch.packet_timestamps_ms[0])
        intervals = record['analysis']['selection_audit']['final_segments']
        for span in intervals:
            active |= ((watch.timestamp_ms >= base + span['start_s'] * 1000) &
                       (watch.timestamp_ms < base + span['end_s'] * 1000))
        ids = np.flatnonzero(active)
        cuts = np.r_[0, 1 + np.flatnonzero((np.diff(ids) != 1) |
                     (np.diff(watch.timestamp_ms[ids]) > 15)), len(ids)]
        starts, samples, eval_count = [], [], 0
        for a, b in zip(cuts[:-1], cuts[1:]):
            eval_count += len(range(int(a), int(b) - 399, 400))
            for start in range(int(a), int(b) - 399, 200):
                take = ids[start:start + 400]
                assert np.allclose(np.diff(watch.timestamp_ms[take]), 10., atol=.001)
                samples.append(take)
                starts.append(int(take[0]))
        assert eval_count == expected_evaluation_counts[person]
        sample_ids = np.stack(samples)
        x = watch.imu[sample_ids].transpose(0, 2, 1).astype(np.float32)
        assert x.shape[1:] == (6, 400) and np.isfinite(x).all()
        windows = dict(x=x, t=watch.timestamp_ms[sample_ids], start=np.array(starts), sample_ids=sample_ids)
        info = dict(person=person, full_name=entry['athlete'], raw_path=str(path), raw_sha256=entry['sha256'],
                    train_windows=len(x), evaluation_windows=eval_count,
                    evaluation_window_seconds=eval_count * 4,
                    unique_training_seconds=np.unique(sample_ids).size / 100,
                    training_window_sha256=hashlib.sha256(x.tobytes()).hexdigest(),
                    clipped_delayed_packets=watch.clipped_delayed_packets,
                    selection='historic_active_intervals_and_input_continuity',
                    phase_labels_present=False, active_intervals=intervals)
        data[person] = windows
        records.append(info)
    return data, records
