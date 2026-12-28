"""Freeze two additional August source athletes using historical activity intervals.

Only raw IMU and historical GPS/activity metadata are read. No phase annotations,
model predictions, July signals, or held-out athlete signals enter this builder.
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from datetime import datetime, timezone, timedelta

import numpy as np

ROOT = Path('/mnt/kayak-lab/SLIP/kayak')
DEST = ROOT / 'data/manifests/august_expanded_unlabeled_20261030'
CACHE = ROOT / 'data/derived/august_expanded_unlabeled_20261030'
PEOPLE = {'庚': ('p07', '20260813/W2/training-session01.jsonl'),
          '辛': ('p08', '20260813/W3/training-session02.jsonl')}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1048576), b''):
            h.update(b)
    return h.hexdigest()


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def source_paths():
    return dict(candidate_manifest=ROOT/'data/manifests/unlabeled_20261026_without_mao_qian/manifest.json',
                exclusion_policy=ROOT/'configs/unlabeled_value_20261026/exclusions.json',
                activity_and_identity=ROOT.parent/'other/results/20260813_50m/20260813_kayak_750m_metrics.json',
                identity_definition=ROOT.parent/'other/src/data_simple_anylysis/analyze_20260813_750m.py',
                activity_time_origin=ROOT.parent/'other/src/data_simple_anylysis/analyze_w1_kayak.py',
                reconstruction=ROOT.parent/'other/src/slip_kayak_transfer/align_video_imu.py')


def build():
    DEST.mkdir(parents=True, exist_ok=False)
    CACHE.mkdir(parents=True, exist_ok=False)
    paths = source_paths()
    candidates = json.loads(paths['candidate_manifest'].read_text())
    policy = json.loads(paths['exclusion_policy'].read_text())
    assert set(policy['excluded_person_ids']) == {'戊', '己'}
    assert candidates['policy_sha256'] == sha(paths['exclusion_policy'])
    entries = {r['relative_path']: r for r in candidates['records']}
    historic = {r['athlete']['full_name']: r for r in json.loads(paths['activity_and_identity'].read_text())}
    spec = importlib.util.spec_from_file_location('august_extra_alignment', paths['reconstruction'])
    align = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = align
    spec.loader.exec_module(align)
    records = []
    for person, (slug, relative) in PEOPLE.items():
        entry = entries[relative]
        row = historic[person]
        path = ROOT.parent/'other/data'/relative
        assert row['status'] == 'ok' and row['selection']['passes_minimum']
        assert '20260813/' + row['source_file'] == relative
        assert row['athlete']['training_stem'] == path.stem
        assert entry['person_id'].startswith(person) and entry['status'] == 'pending_metadata'
        assert sha(path) == entry['sha256']
        watch = align.read_watch_jsonl(path, 100.)
        assert np.isfinite(watch.imu).all()
        span = row['selection']
        base = float(watch.packet_timestamps_ms[0])
        active = (watch.timestamp_ms >= base + 1000*span['start_s']) & (watch.timestamp_ms < base + 1000*span['end_s'])
        ids = np.flatnonzero(active)
        cuts = np.r_[0, 1+np.flatnonzero((np.diff(ids) != 1) | (np.diff(watch.timestamp_ms[ids]) > 15)), len(ids)]
        samples = []
        for a, b in zip(cuts[:-1], cuts[1:]):
            for start in range(int(a), int(b)-399, 200):
                take = ids[start:start+400]
                assert np.allclose(np.diff(watch.timestamp_ms[take]), 10., atol=.001)
                samples.append(take)
        sample_ids = np.stack(samples)
        x = watch.imu[sample_ids].transpose(0, 2, 1).astype('float32')
        assert x.shape[1:] == (6, 400) and np.isfinite(x).all()
        dest = CACHE/(slug+'.npz')
        np.savez_compressed(dest, x=x, t=watch.timestamp_ms[sample_ids], start=sample_ids[:, 0], sample_ids=sample_ids)
        records.append(dict(person=person, slug=slug, raw_path=str(path), raw_sha256=sha(path),
            relative_path=relative, cache=str(dest), cache_sha256=sha(dest), train_windows=len(x),
            unique_training_seconds=np.unique(sample_ids).size/100., reconstructed_active_seconds=len(ids)/100.,
            historical_activity_start_s=span['start_s'], historical_activity_end_s=span['end_s'],
            activity_time_origin='first raw packet timestamp', activity_origin_ms=base,
            selected_timestamp_min_ms=float(watch.timestamp_ms[sample_ids].min()),
            selected_timestamp_max_ms=float(watch.timestamp_ms[sample_ids].max()),
            unlabeled_x_sha256=hashlib.sha256(x.tobytes()).hexdigest(),
            previous_status=entry['status'], admission='user_authorized_expanded_source_pool_historic_person_and_activity_mapping',
            wear_side='unknown; not one of user-confirmed right-wrist athletes',
            identity=row['athlete'], phase_labels_read=False, phase_labels_present=False,
            selection_uses_model_confidence=False, clipped_delayed_packets=watch.clipped_delayed_packets,
            prior_phase_pairing='unreliable_not_used' if person=='庚' else 'not_in_frozen_phase_cohort'))
    result = dict(created_at=datetime.now(timezone(timedelta(hours=8))).isoformat(),
        protocol='expanded-August-unlabeled-v1-20261030', people=list(PEOPLE), records=records,
        excluded_people=policy['excluded_person_ids'], outer_test_excluded='甲', july_used=False,
        source_references={k: dict(path=str(p), sha256=sha(p)) for k,p in paths.items()},
        builder=dict(path=str(Path(__file__)), sha256=sha(Path(__file__))),
        no_phase_labels=True, model_confidence_used_for_admission=False,
        other_august_records='Gold source windows unchanged; Liu held out; Mao/Qian excluded; unnamed short/test sessions lack reliable person/activity mapping; Zheng has no matched usable main session',
        historical_manifests_unchanged=True)
    dump(DEST/'manifest.json', result)
    print(json.dumps(result, ensure_ascii=False), flush=True)


def load(expected_hash):
    path = DEST/'manifest.json'
    assert sha(path) == expected_hash
    manifest = json.loads(path.read_text())
    assert manifest['people'] == ['庚', '辛'] and not manifest['july_used'] and manifest['no_phase_labels']
    for v in manifest['source_references'].values():
        assert sha(v['path']) == v['sha256']
    data = {}
    for r in manifest['records']:
        assert r['person'] not in {'甲', '乙', '丙', '丁', '戊', '己'}
        assert r['relative_path'].startswith('20260813/')
        assert sha(r['raw_path']) == r['raw_sha256'] and sha(r['cache']) == r['cache_sha256']
        with np.load(r['cache']) as z:
            assert set(z.files) == {'x', 't', 'start', 'sample_ids'}
            windows = {k:z[k].copy() for k in z.files}
        assert hashlib.sha256(windows['x'].tobytes()).hexdigest() == r['unlabeled_x_sha256']
        assert len(windows['x']) == r['train_windows'] and np.isfinite(windows['x']).all()
        data[r['person']] = dict(unlabeled=windows, record=r)
    return data, manifest


if __name__ == '__main__':
    build()
