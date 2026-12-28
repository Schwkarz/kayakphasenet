"""Optional fixed probability correction. NumPy only; no model or seed logic."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

DEFAULT_PRIOR = Path(__file__).with_name('exported_prior.json')


def load_prior(path=DEFAULT_PRIOR):
    """Read the exported, source-selected rule; verify its fixed values."""
    record = json.loads(Path(path).read_text(encoding='utf-8'))
    assert record['candidate'] == {'id': 'logprior03', 'kind': 'logprior', 'weight': 0.3}
    assert record['probability_floor'] == 1e-12
    assert record['class_order'] == ['entry_catch', 'pull_drive', 'exit_release', 'recovery']
    counts = np.asarray(record['class_counts'], dtype=np.int64)
    assert np.array_equal(counts, [6449, 10549, 5058, 32541])
    prior = np.asarray(record['prior'], dtype=np.float64)
    assert np.array_equal(prior, (counts + 1) / (counts.sum() + 4))
    return record


def apply_prior(probabilities, prior_path=DEFAULT_PRIOR):
    """Return (corrected probabilities [...,4], class IDs [...]).

    Input must be four-class probabilities, not logits, in the frozen class
    order. The original array is not modified. Output probabilities use float64
    to reproduce the saved experiment exactly. No timestamp, labels, subject,
    seed, neural weights, or future observations are needed.
    """
    record = load_prior(prior_path)
    original = np.asarray(probabilities)
    if original.ndim < 1 or original.shape[-1] != 4:
        raise ValueError('Expected probabilities with shape [..., 4].')
    p = np.asarray(original, dtype=np.float64).reshape(-1, 4)
    if not np.isfinite(p).all() or (p < 0).any() or (p > 1.0 + 1e-6).any():
        raise ValueError('Input must contain finite probabilities in [0, 1].')
    if not np.allclose(p.sum(axis=-1), 1.0, rtol=1e-5, atol=1e-6):
        raise ValueError('Class probabilities must sum to one; apply softmax to logits first.')
    logits = np.log(np.maximum(p, record['probability_floor'])) + record['candidate']['weight'] * np.log(record['prior'])
    exp = np.exp(logits - logits.max(axis=1, keepdims=True))
    corrected = (exp / exp.sum(axis=1, keepdims=True)).reshape(original.shape)
    return corrected, corrected.argmax(axis=-1)


def main():
    ap = argparse.ArgumentParser(description='Apply frozen optional logprior03 correction to saved probabilities.')
    ap.add_argument('input', type=Path, help='.npy array or .npz file containing [...,4] probabilities')
    ap.add_argument('output', type=Path, help='New .npz output; an existing file is never overwritten')
    ap.add_argument('--key', default='probabilities', help='Input .npz key')
    ap.add_argument('--prior', type=Path, default=DEFAULT_PRIOR)
    args = ap.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if args.output.suffix != '.npz':
        raise ValueError('Output must have .npz extension.')
    if args.input.suffix == '.npz':
        with np.load(args.input, allow_pickle=False) as z:
            original = z[args.key]
    elif args.input.suffix == '.npy':
        original = np.load(args.input, allow_pickle=False)
    else:
        raise ValueError('Input must be .npy or .npz.')
    corrected, pred = apply_prior(original, args.prior)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, probabilities=corrected, predictions=pred,
                        original_probabilities=original,
                        prior_sha256=np.array(hashlib.sha256(args.prior.read_bytes()).hexdigest()),
                        class_order=np.array(load_prior(args.prior)['class_order']))
    print(json.dumps(dict(output=str(args.output), shape=list(corrected.shape), rule='logprior03'), ensure_ascii=False))


if __name__ == '__main__':
    main()
