"""Read-only cross-checks. Recount val; Area5 uses only the sealed count ledger."""
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from pathlib import Path
import sys

import numpy as np
from PIL import Image

from preflight import CKPT, HERE, R, DATA, init, torch
from r53_predict import checkpoint, fit, reference
from r53_score import verify, compare, read, digest, MODES, PAIRS, SENS
from r53_stats import RARE
from round13_transfer_score import sample_index


def exact(hist):
    pooled = hist.sum(axis=0).tolist()
    ratios = []
    for index, row in enumerate(pooled):
        hits = row[index]
        total = sum(row) + sum(column[index] for column in pooled) - hits
        ratios.append(Fraction(hits, max(1, total)))
    return sum(ratios) / 8, (ratios[4] + ratios[7]) / 2


def verify_gate(run, step):
    result = compare(run, step, write=False)
    values, alerts = {}, {}
    for arm, tag in [('C0', 'C0'), ('A', f'A{step}'), ('B', f'B{step}')]:
        with np.load(run / tag / 'val_counts.npz', allow_pickle=False) as saved:
            hist = saved['hist'][:, saved['modes'].tolist().index('balanced')]
        values[arm] = exact(hist)
        alerts[arm] = []
        for index in RARE.values():
            absent = [image for image in hist if not image[index].any()]
            valid = sum(int(image.sum()) for image in absent)
            counts = [int(image[:, index].sum()) for image in absent]
            assert valid > 0
            alerts[arm].extend([sum(value >= 16 for value in counts), Fraction(sum(counts), valid)])
    baseline, rare = values['C0']
    if step == 200:
        stop = all(values[arm][0] + Fraction(1, 200) <= baseline and values[arm][1] <= rare for arm in 'AB')
        decision = 'early_stop' if stop else 'resume_400'
    else:
        improved = values['B'][0] - baseline >= Fraction(1, 200) and values['B'][1] >= rare
        quiet = all(after <= before for after, before in zip(alerts['B'], alerts['C0']))
        decision = 'heldout' if improved and quiet else 'retain_C0'
    assert decision == result['action']
    print('PASS exact fractional gate', step, decision)


def verify_tag(run, tag, part='val'):
    scores, hist, ids, groups = verify(run, tag, part)
    folder = run / tag
    params = read(folder / 'model.json')
    assert digest(folder / 'samples.npz') == params['samples']
    with np.load(folder / 'samples.npz', allow_pickle=False) as archive:
        samples = {key: archive[key] for key in archive.files}
    assert samples['x'].shape == (104, 1024, 8) and samples['x'].dtype == np.uint16
    assert int((samples['y'] != 255).sum()) == 87080
    np.testing.assert_array_equal(samples['coords'], np.stack([sample_index(key) for key in samples['ids']]))
    if tag == 'C0':
        reference(samples)
    for field, keep in [('params', slice(None)), ('sensitivity', ~np.isin(samples['ids'], params['omit']))]:
        for key, value in fit(samples, keep).items():
            np.testing.assert_allclose(value, params[field][key], atol=1e-12, rtol=1e-12)
    if part == 'val':
        def recount(key):
            with Image.open(DATA / 'labels_trainid' / (key + '.png')) as image:
                truth = np.asarray(image).ravel().astype(np.int64)
            with np.load(folder / 'val' / (key + '.npz'), allow_pickle=False) as data:
                pred = data['pred'].reshape(4, -1)
            mask = truth != 255
            result = np.zeros((4, 8, 8), dtype=np.int64)
            for index, guess in enumerate(pred):
                np.add.at(result[index], (truth[mask], guess[mask]), 1)
            return result

        with ThreadPoolExecutor(5) as pool:
            for key, actual, expected in zip(ids, pool.map(recount, ids), hist):
                np.testing.assert_array_equal(actual, expected, err_msg=key)
    else:
        assert len(set(groups)) == 68 and len(ids) == 373
    for index, mode in enumerate(list(MODES) + ([SENS] if part == 'val' else [])):
        miou, rare = exact(hist[:, index])
        np.testing.assert_allclose([float(miou), float(rare)], [scores[mode]['miou'], scores[mode]['rare']],
                                   rtol=0., atol=1e-15)
    print('PASS refit, samples, pooled ratios,', 'val recount' if part == 'val' else 'heldout counts', tag, len(ids))


def verify_train(run, tag):
    torch.set_num_threads(2)
    network, adapters, decoder = init('cpu')
    original = torch.load(CKPT, weights_only=True, map_location='cpu')['model']
    path, info, state = checkpoint(run, tag)
    saved = torch.load(path, weights_only=True, map_location='cpu')
    network.load_state_dict(state, strict=True)
    assert all(torch.equal(value, state[name]) for name, value in network.state_dict().items())
    trainable = [name for name, _ in adapters + decoder]
    assert trainable == read(run / 'audit.json')['trainable']
    changed = []
    for name, value in network.named_parameters():
        if not torch.equal(value, original[name]):
            assert name in trainable, name
            changed.append(name)
    assert any(name.startswith('decoder.') for name in changed) and any('.linear_' in name for name in changed)
    optimizer = torch.optim.AdamW([dict(params=[value for _, value in adapters], lr=2e-6),
                                   dict(params=[value for _, value in decoder], lr=2e-5)], weight_decay=.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=400)
    optimizer.load_state_dict(saved['optimizer'])
    scheduler.load_state_dict(saved['scheduler'])
    assert scheduler.last_epoch == info['step'] and len(optimizer.state) == len(saved['optimizer']['state'])
    for param, moments in optimizer.state.items():
        for key in ('exp_avg', 'exp_avg_sq'):
            assert moments[key].shape == param.shape and torch.isfinite(moments[key]).all()
    if info['step'] == 400:
        prior = torch.load(run / tag[0] / 'step200.pt', map_location='cpu', weights_only=True)
        assert prior['cfg'] == saved['cfg'] and prior['order'] == saved['order']
        assert not torch.equal(saved['model']['decoder.linear_pred.weight'], prior['model']['decoder.linear_pred.weight'])
        first = read(run / 'jobs' / ('train' + tag) / 'end.json')['steps'][0]
        assert first['updates'] == 201 and first['lr'] == prior['scheduler']['_last_lr']
    print('PASS strict checkpoint, frozen parameters, AdamW, scheduler', tag, len(changed), 'changed', info['sha'])


def main(run, stage):
    assert __debug__ and run.parent == R / 'runs/r53'
    if stage == 'all':
        status = read(run / 'gpu_done.json')['action']
        verify_tag(run, 'C0')
        for step in ([200] if status == 'early_stop' else [200, 400]):
            for arm in 'AB':
                tag = arm + str(step)
                verify_train(run, tag)
                verify_tag(run, tag)
            verify_gate(run, step)
        if status == 'heldout':
            for tag in ('C0', 'A400', 'B400'):
                verify_tag(run, tag, 'heldout')
            compare(run, 400, 'heldout', write=False)
    elif stage.startswith('train'):
        verify_train(run, stage[5:])
    else:
        verify_tag(run, stage)


if __name__ == '__main__':
    main(Path(sys.argv[1]).resolve(), sys.argv[2])