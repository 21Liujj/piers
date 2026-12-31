"""Score only sealed predictions. No model initialization or selection on Area5."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import sys

import numpy as np
from PIL import Image

from r53_stats import MODES, PAIRS, count, metrics, gate, paired
from round13_transfer import ROOT, digest, manifest, read, save

HERE = Path(__file__).resolve().parent
DATA = ROOT.parent / 'data_extra/R53_SPAN8'
SOURCE = read(HERE / 'data.json')
SENS = 'balanced_calib103'
TAGS = ('C0', 'A400', 'B400')


def ledger(run, tag, part):
    folder = run / tag
    record = read(folder / f'{part}.json')
    assert record['tag'] == tag and record['part'] == part and record['predict'] == digest(HERE / 'r53_predict.py')
    assert record['model'] == digest(folder / 'model.json')
    model = read(folder / 'model.json')
    assert model['samples'] == digest(folder / 'samples.npz') and model['primary'] == 'balanced'
    assert model['modes'] == list(MODES) and model['tag'] == tag
    if tag == 'C0':
        assert max(model['reference_delta'].values()) <= 1e-6
    else:
        assert model['checkpoint']['sha'] == digest(run / tag[0] / ('step' + tag[1:] + '.pt'))
    rows = record['records']
    ids = [row['key'] for row in rows]
    groups = read(run / 'audit.json')['groups'][part]
    assert len(ids) == len(set(ids)) == (104 if part == 'val' else 373) and set(ids) == set(groups)
    if part == 'heldout':
        assert ids == [row['key'] for row in manifest() if row['part'] == part]
    else:
        assert ids == list(groups)
    for row in rows:
        key = row['key']
        assert row['rgb'] == SOURCE['files'][key]['image'] and SOURCE['files'][key]['split'] == part
        assert row['sha'] == digest(folder / part / (key + '.npz'))
    return ids, [groups[key] for key in ids]


def score(run, tag, part):
    folder = run / tag
    if part == 'heldout':
        sealed = read(run / 'heldout_seal.json')
        assert sealed == {name: digest(run / name / 'heldout.json') for name in TAGS}
    ids, groups = ledger(run, tag, part)
    modes = list(MODES) + ([SENS] if part == 'val' else [])

    def one(key):
        path = DATA / 'labels_trainid' / (key + '.png')
        assert digest(path) == SOURCE['files'][key]['label']
        with Image.open(path) as image:
            truth = np.asarray(image)
        with np.load(folder / part / (key + '.npz'), allow_pickle=False) as saved:
            predictions = saved['pred']
        assert predictions.shape == (len(modes), 512, 1024)
        return np.stack([count(truth, pred) for pred in predictions])

    with ThreadPoolExecutor(6) as pool:
        hist = np.stack(list(pool.map(one, ids)))
    assert np.all(hist.sum(3) == hist[:, :1].sum(3))
    np.testing.assert_array_equal(hist[:, 0].sum((0, 2)), SOURCE['counts'][part])
    if part == 'heldout' and tag == 'C0':
        with np.load(ROOT / 'results/round13/transfer/paired.npz', allow_pickle=False) as old:
            assert old['ids'].tolist() == ids and old['groups'].tolist() == groups
            for index, mode in enumerate(modes):
                previous = old['hist'][:, old['arms'].tolist().index('c4_index_' + mode)]
                np.testing.assert_array_equal(hist[:, index], previous)
    path = folder / f'{part}_counts.npz'
    with path.open('xb') as stream:
        np.savez_compressed(stream, hist=hist, ids=ids, groups=groups, modes=modes,
                            gt_sha=[SOURCE['files'][key]['label'] for key in ids])
    scores = {mode: metrics(hist[:, index]) for index, mode in enumerate(modes)}
    save(folder / f'{part}_scores.json', dict(tag=tag, scores=scores, counts=digest(path),
                                             predictions=digest(folder / f'{part}.json')))
    print('PASS', tag, part, {mode: row['miou'] for mode, row in scores.items()}, flush=True)
    print('balanced', json.dumps({key: value for key, value in scores['balanced'].items() if key != 'matrix'}))
    return scores


def verify(run, tag, part):
    folder = run / tag
    path = folder / f'{part}_counts.npz'
    report = read(folder / f'{part}_scores.json')
    assert report['counts'] == digest(path) and report['predictions'] == digest(folder / f'{part}.json')
    ids, groups = ledger(run, tag, part)
    with np.load(path, allow_pickle=False) as saved:
        assert saved['ids'].tolist() == ids and saved['groups'].tolist() == groups
        assert saved['gt_sha'].tolist() == [SOURCE['files'][key]['label'] for key in ids]
        hist = saved['hist']
        modes = saved['modes'].tolist()
        assert modes == list(MODES) + ([SENS] if part == 'val' else [])
    assert report['scores'] == {mode: metrics(hist[:, index]) for index, mode in enumerate(modes)}
    return report['scores'], hist, ids, groups


def compare(run, step, part='val', write=True):
    tags = {'C0': 'C0', 'A': f'A{step}', 'B': f'B{step}'}
    scores, histograms = {}, {}
    for arm, tag in tags.items():
        values, hist, ids, groups = verify(run, tag, part)
        if arm == 'C0':
            ordered = (ids, groups)
        else:
            assert (ids, groups) == ordered and np.array_equal(hist.sum(3), histograms['C0'].sum(3))
        scores[arm], histograms[arm] = values, hist
    deltas = {mode: {left + '-' + right: 100 * (scores[left][mode]['miou'] - scores[right][mode]['miou'])
                     for left, right in PAIRS} for mode in scores['C0']}
    if part == 'val':
        result = dict(**gate(step, scores), delta_pp=deltas,
                      inputs={tag: digest(run / tag / 'val_scores.json') for tag in tags.values()})
        path = run / f'gate{step}.json'
    else:
        assert step == 400 and len(set(groups)) == 68
        near = read(run / 'audit.json')['near']
        omit = {key for rule in near.values() for left, right, _ in rule['review_pairs'] for key in (left, right)}
        keep = np.array([key not in omit for key in ids])
        assert keep.sum() == 371
        result = dict(delta_pp=deltas, rooms=68, seed=1234, draws=10000, paired={}, omit_near={})
        for index, mode in enumerate(MODES):
            data = {arm: hist[:, index] for arm, hist in histograms.items()}
            result['paired'][mode] = paired(data, groups)
            result['omit_near'][mode] = {arm: metrics(hist[keep]) for arm, hist in data.items()}
        path = run / 'heldout_results.json'
    if write:
        save(path, result)
    else:
        assert result == read(path)
    print('PASS', path.name, result.get('action'), deltas['balanced'], result.get('checks'))
    return result


def main(run, stage):
    assert __debug__ and run.parent == ROOT / 'runs/r53'
    if stage == 'C0':
        score(run, stage, 'val')
    elif stage in ('200', '400'):
        for arm in 'AB':
            score(run, arm + stage, 'val')
        compare(run, int(stage))
    elif stage == 'seal':
        assert compare(run, 400, write=False)['action'] == 'heldout'
        for tag in TAGS:
            ledger(run, tag, 'heldout')
        save(run / 'heldout_seal.json', {tag: digest(run / tag / 'heldout.json') for tag in TAGS})
    elif stage == 'heldout':
        assert (run / 'heldout_seal.json').exists()
        for tag in TAGS:
            score(run, tag, 'heldout')
        compare(run, 400, part='heldout')
    else:
        raise ValueError(stage)


if __name__ == '__main__':
    main(Path(sys.argv[1]).resolve(), sys.argv[2])