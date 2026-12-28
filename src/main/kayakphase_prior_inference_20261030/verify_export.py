"""Verify the independent entry against all three already saved final outputs.

No labels are read and no scores/candidates are selected by this verification.
"""
import hashlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path
import numpy as np

ROOT = Path('/mnt/kayak-lab/SLIP/kayak')
HERE = Path(__file__).resolve().parent
OUT = ROOT/'experiments/kayakphase_temporal_decode/20261030_export'


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1048576), b''):
            h.update(b)
    return h.hexdigest()


def main():
    assert not OUT.exists(), 'Preserve prior verification; no overwrite.'
    OUT.mkdir(parents=True)
    spec = importlib.util.spec_from_file_location('standalone_prior', HERE/'apply_prior.py')
    A = importlib.util.module_from_spec(spec); spec.loader.exec_module(A)
    freeze_path = ROOT/'experiments/kayakphase_temporal_decode/20261030_final/final_frozen_before_outer.json'
    freeze = json.loads(freeze_path.read_text()); exported = A.load_prior()
    assert sha(freeze_path) == exported['final_freeze_sha256']
    assert freeze['all_source_statistics']['prior'] == exported['prior']
    assert freeze['selected_candidate'] == exported['candidate']
    checks = []
    for seed in [42, 43, 44]:
        inp = freeze['inputs'][str(seed)]
        assert sha(inp['prediction_path']) == inp['prediction_sha256']
        saved = ROOT/'runs'/f'20261030_kayakphase_temporal_decode_logprior03_seed{seed}'/'predictions/test_predictions.npz'
        with np.load(inp['prediction_path']) as z:
            original = z['probabilities']
        snapshot = original.copy()
        got, pred = A.apply_prior(original)
        assert np.array_equal(original, snapshot)
        with np.load(saved) as z:
            expected_p, expected_pred = z['probabilities'], z['predictions']
            assert np.array_equal(z['original_probabilities'], original)
        assert np.array_equal(got, expected_p) and np.array_equal(pred, expected_pred)
        assert np.array_equal(A.apply_prior(original.reshape(-1,4))[0], got.reshape(-1,4))
        assert np.array_equal(A.apply_prior(original.reshape(-1,4)[0])[0], got.reshape(-1,4)[0])
        cli_output = OUT/f'seed{seed}_standalone.npz'
        subprocess.run([sys.executable, str(HERE/'apply_prior.py'), inp['prediction_path'], str(cli_output)], check=True)
        with np.load(cli_output) as z:
            assert np.array_equal(z['probabilities'], expected_p) and np.array_equal(z['predictions'], expected_pred)
        checks.append(dict(seed=seed, input_path=inp['prediction_path'], input_sha256=sha(inp['prediction_path']),
                           saved_result=str(saved), saved_result_sha256=sha(saved),
                           output_path=str(cli_output), output_sha256=sha(cli_output),
                           probabilities_exact=True, predictions_exact=True,
                           max_abs_probability_difference=float(np.max(np.abs(got-expected_p))),
                           input_unchanged=True, supports_arbitrary_leading_dimensions=True,
                           cli_exact=True, points=int(pred.size)))
    result = dict(status='passed', role='standalone_export_reproduction', checks=checks,
                  final_freeze_sha256=sha(freeze_path), source_prior_people=['乙','丙','丁'],
                  seed_adaptation=False, new_training=False, production_default_changed=False,
                  label_arrays_read=False,
                  files={str(p):sha(p) for p in [HERE/'apply_prior.py', HERE/'verify_export.py', HERE/'exported_prior.json', HERE/'README.md']})
    (OUT/'verification.json').write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps(dict(status='passed', seeds=[42,43,44], output=str(OUT/'verification.json')), ensure_ascii=False))


if __name__ == '__main__':
    main()
