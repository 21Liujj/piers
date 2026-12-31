"""R53 pooled SPAN8 metrics, fixed validation gates and room-paired deltas."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'scripts/paper'))
from round9_verify import weights

MODES = ('raw', 'macro', 'balanced')
RARE = {'sofa': 4, 'window': 7}
PAIRS = (('B', 'C0'), ('A', 'C0'), ('B', 'A'))


def count(truth, prediction):
    assert truth.shape == prediction.shape and np.all((truth < 8) | (truth == 255))
    assert truth.dtype == prediction.dtype == np.uint8 and prediction.max() < 8
    valid = truth != 255
    return np.bincount(8 * truth[valid] + prediction[valid], minlength=64).reshape(8, 8)


def ratio(num, den):
    return float(num / den) if den else None


def metrics(hist):
    assert hist.ndim == 3 and hist.shape[1:] == (8, 8) and hist.min() >= 0
    pooled = hist.sum(0, dtype=np.int64)
    hits = pooled.diagonal()
    support, predicted = pooled.sum(1), pooled.sum(0)
    iou = hits / (support + predicted - hits).clip(1)
    result = dict(iou=iou.tolist(), miou=float(iou.mean()), rare=float(iou[[4, 7]].mean()),
                  accuracy=ratio(hits.sum(), pooled.sum()), matrix=pooled.tolist())
    for name, index in RARE.items():
        absent = hist[:, index, :].sum(1) == 0
        false = hist[absent, :, index].sum(1)
        valid = int(hist[absent].sum())
        result[name] = dict(precision=ratio(hits[index], predicted[index]),
                            recall=ratio(hits[index], support[index]), absent=int(absent.sum()),
                            alarms=int((false >= 16).sum()) if valid else None,
                            pixels=int(false.sum()), valid=valid, area=ratio(false.sum(), valid))
    return result


def gate(step, scores):
    assert step in (200, 400) and set(scores) == {'C0', 'A', 'B'}
    ref, ordinary, weighted = [scores[key]['balanced'] for key in ('C0', 'A', 'B')]
    if step == 200:
        checks = {key: row['miou'] <= ref['miou'] - .005 and row['rare'] <= ref['rare']
                  for key, row in [('A_drop', ordinary), ('B_drop', weighted)]}
        action = 'early_stop' if all(checks.values()) else 'resume_400'
    else:
        checks = dict(miou=weighted['miou'] >= ref['miou'] + .005, rare=weighted['rare'] >= ref['rare'])
        for name in RARE:
            assert all(row[name]['absent'] == ref[name]['absent'] and row[name]['valid'] == ref[name]['valid']
                       for row in (ordinary, weighted))
            for field in ('alarms', 'area'):
                base, value = ref[name][field], weighted[name][field]
                checks[name + '_' + field] = base is not None and value is not None and value <= base
        action = 'heldout' if all(checks.values()) else 'retain_C0'
    return dict(step=step, mode='balanced', checks=checks, action=action)


def paired(histograms, groups):
    rooms, inverse = np.unique(groups, return_inverse=True)
    draws = weights(len(rooms))
    assert draws.shape == (10001, len(rooms)) and (draws[0] == 1).all()
    values = {}
    for arm, hist in histograms.items():
        assert hist.shape == (len(groups), 8, 8)
        pooled = np.zeros((len(rooms), 8, 8), dtype=np.int64)
        np.add.at(pooled, inverse, hist)
        hits = pooled.diagonal(axis1=1, axis2=2)
        union = pooled.sum(1) + pooled.sum(2) - hits
        values[arm] = ((draws @ hits) / (draws @ union).clip(1)).mean(1)
    result = {}
    for left, right in PAIRS:
        delta = 100 * (values[left] - values[right])
        result[left + '-' + right] = dict(pp=float(delta[0]), ci95=np.percentile(delta[1:], [2.5, 97.5]).tolist())
    return result


def selftest():
    truth = np.array([0] * 16 + [255], np.uint8)
    guess = np.array([4] * 17, np.uint8)
    first = count(truth, guess)
    assert first.sum() == first[0, 4] == 16
    guess[0] = 0
    second = count(truth, guess)
    hist = np.stack([first, second])
    ref = metrics(hist)
    assert ref['sofa']['alarms'] == 1 and ref['sofa']['area'] == 31 / 32 and ref['miou'] == 1 / 256
    assert ref['window']['precision'] is None and ref['sofa']['recall'] is None
    ref['miou'] = .5
    scores = {arm: {'balanced': dict(ref, miou=value)} for arm, value in [('C0', .5), ('A', .495), ('B', .495)]}
    assert gate(200, scores)['action'] == 'early_stop'
    candidate = scores['B']['balanced']
    candidate['rare'] = .00001
    assert gate(200, scores)['action'] == 'resume_400'
    candidate.update(miou=.505, rare=0.)
    assert gate(400, scores)['action'] == 'heldout'
    candidate['miou'] = .504999999
    assert gate(400, scores)['action'] == 'retain_C0'
    candidate.update(miou=.51, window=dict(ref['window'], area=.00001))
    assert gate(400, scores)['action'] == 'retain_C0'
    empty = metrics(np.eye(8, dtype=np.int64)[None])
    for row in scores.values():
        row['balanced']['window'] = empty['window']
    assert empty['window']['alarms'] is None and gate(400, scores)['action'] == 'retain_C0'
    trial = paired({'A': hist, 'B': hist, 'C0': hist[::-1]}, ['same', 'same'])
    assert all(row == dict(pp=0., ci95=[0., 0.]) for row in trial.values())
    trial = paired({'A': hist, 'B': hist.copy(), 'C0': hist[::-1]}, ['one', 'two'])
    assert trial['B-A']['ci95'] == [0., 0.] and trial['B-C0']['ci95'] == [-.78125, .78125]
    print('PASS confusion, ignore, pooled mIoU, absence, both gates, paired room bootstrap')


if __name__ == '__main__':
    selftest()