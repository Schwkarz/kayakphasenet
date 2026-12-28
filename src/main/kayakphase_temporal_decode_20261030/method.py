"""Engineering postprocessors; no neural training and no ACS-HAR contribution.

Decode boundaries depend only on timestamp/sample/session continuity. Labels are
used solely to estimate training-person statistics and to score saved outputs.
"""
import numpy as np


def sequence_ranges(timestamp_ms, sample_index, session_id=None):
    t = np.asarray(timestamp_ms).reshape(-1)
    idx = np.asarray(sample_index).reshape(-1)
    assert len(t) == len(idx) and len(t) and np.isfinite(t).all()
    breaks = (np.abs(np.diff(t) - 10.0) > 1e-3) | (np.diff(idx) != 1)
    if session_id is not None:
        s = np.asarray(session_id).reshape(-1)
        assert len(s) == len(t)
        breaks |= s[1:] != s[:-1]
    cuts = np.r_[0, 1 + np.flatnonzero(breaks), len(t)]
    return [(int(a), int(b)) for a, b in zip(cuts[:-1], cuts[1:])]


def sufficient_statistics(labels, timestamps, indices, session_id):
    """Unique training-window coverage; never bridge invalid labels or people."""
    y = np.asarray(labels).reshape(-1)
    counts = np.bincount(y[y >= 0], minlength=4).astype(np.int64)
    transitions = np.zeros((4, 4), dtype=np.int64)
    ranges = sequence_ranges(timestamps, indices, session_id)
    for a, b in ranges:
        yy = y[a:b]
        mask = (yy[:-1] >= 0) & (yy[1:] >= 0)
        np.add.at(transitions, (yy[:-1][mask], yy[1:][mask]), 1)
    return counts, transitions, ranges


def combine_statistics(records):
    counts = np.sum([r['class_counts'] for r in records], axis=0)
    transitions = np.sum([r['transition_counts'] for r in records], axis=0)
    # Fixed add-one smoothing includes every possible transition, not hard rules.
    prior = (counts + 1) / (counts.sum() + 4)
    matrix = (transitions + 1) / (transitions.sum(axis=1, keepdims=True) + 4)
    return dict(class_counts=counts.tolist(), transition_counts=transitions.tolist(),
                prior=prior.tolist(), transition=matrix.tolist(), smoothing=1.0)


def moving_average(p, width):
    n = len(p)
    lo = np.maximum(np.arange(n) - width // 2, 0)
    hi = np.minimum(np.arange(n) + width // 2 + 1, n)
    cumulative = np.concatenate([np.zeros((1, 4)), p.cumsum(axis=0)], axis=0)
    return (cumulative[hi] - cumulative[lo]) / (hi - lo)[:, None]


def viterbi(p, transition, prior, weight):
    emission = np.log(np.maximum(p, 1e-12))
    log_transition = weight * np.log(transition)
    delta = emission[0] + weight * np.log(prior)
    back = np.zeros((len(p), 4), dtype=np.int8)
    for i in range(1, len(p)):
        scores = delta[:, None] + log_transition
        back[i] = scores.argmax(axis=0)
        delta = scores.max(axis=0) + emission[i]
    output = np.empty(len(p), dtype=np.int64)
    output[-1] = delta.argmax()
    for i in range(len(p) - 1, 0, -1):
        output[i - 1] = back[i, output[i]]
    return output


def decode(probabilities, timestamp_ms, sample_index, candidate, statistics,
           session_id=None):
    p = np.asarray(probabilities, dtype=np.float64).reshape(-1, 4)
    assert np.isfinite(p).all() and (p >= 0).all()
    ranges = sequence_ranges(timestamp_ms, sample_index, session_id)
    emitted = p.copy()
    pred = np.empty(len(p), dtype=np.int64)
    for a, b in ranges:
        kind = candidate['kind']
        if kind == 'mean':
            emitted[a:b] = moving_average(p[a:b], candidate['width'])
        elif kind == 'logprior':
            logits = np.log(np.maximum(p[a:b], 1e-12)) + candidate['weight'] * np.log(statistics['prior'])
            exp = np.exp(logits - logits.max(axis=1, keepdims=True))
            emitted[a:b] = exp / exp.sum(axis=1, keepdims=True)
        if kind == 'viterbi':
            pred[a:b] = viterbi(p[a:b], np.asarray(statistics['transition']),
                                np.asarray(statistics['prior']), candidate['weight'])
        else:
            assert kind in ('identity', 'mean', 'logprior')
            pred[a:b] = emitted[a:b].argmax(axis=1)
    return pred, emitted, ranges


def self_test():
    p = np.array([[.9,.05,.03,.02],[.1,.8,.05,.05],[.2,.1,.6,.1],[.1,.2,.1,.6]])
    t = np.array([0.,10.,40.,50.]); ids = np.array([0,1,4,5])
    ranges = sequence_ranges(t, ids)
    assert ranges == [(0,2),(2,4)]
    stats = dict(prior=[.25]*4, transition=np.full((4,4),.25).tolist())
    pred, e, _ = decode(p,t,ids,dict(kind='mean',width=3),stats)
    assert np.allclose(e[:2],p[:2].mean(axis=0))
    assert np.allclose(e[2:],p[2:].mean(axis=0))
    vi = viterbi(p,np.full((4,4),.25),np.full(4,.25),.3)
    assert np.array_equal(vi,p.argmax(axis=1))
    c,tr,_ = sufficient_statistics(np.array([0,-100,2,3]),t,ids,np.zeros(4))
    assert c.tolist()==[1,0,1,1] and tr.sum()==1 and tr[2,3]==1
    assert np.array_equal(decode(p,t,ids,dict(kind='identity'),stats)[0],p.argmax(axis=1))
    return dict(gap_reset='passed',unknown_does_not_bridge_statistics='passed',
                identity='passed',uniform_viterbi='passed')
