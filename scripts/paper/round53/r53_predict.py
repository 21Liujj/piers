"""R53: one engine per checkpoint, one streaming posterior per RGB. No evaluation labels."""
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
import hashlib
import json
import shutil
import sys

import numpy as np
from PIL import Image

from preflight import DATA, CKPT, SHA, HERE, R, torch, weights
from r53_stats import MODES
from indoor_matched_semantic import IndoorSemanticEngine, lora_sha
from round9_i2_rope import bind_cross_only, rotate_selected
from round13_transfer import Posterior, digest, read, save, manifest, LORA, STAGE1, cost, layout
import round13_transfer_score as calib

ARCHIVE = R / 'results/round13/transfer'
FILES = read(HERE / 'data.json')['files']
PATH = 'c4_index'


def check_space(folder):
    assert shutil.disk_usage(folder).free > 4 * 2**30 + 256 * 2**20


def load_input(key, label=False):
    record = FILES[key]
    assert not label or record['split'] == 'calib'
    path = DATA / ('labels_trainid' if label else 'images') / (key + '.png')
    assert digest(path) == record['label' if label else 'image'], key
    with Image.open(path) as image:
        assert image.size == (1024, 512)
        return np.array(image if label else image.convert('RGB'))


def checkpoint(run, tag):
    if tag == 'C0':
        assert digest(CKPT) == STAGE1 == SHA
        return CKPT, dict(sha=SHA, lora=LORA, step=0), torch.load(CKPT, map_location='cpu', weights_only=True)['model']
    assert tag in ('A200', 'B200', 'A400', 'B400')
    arm, step = tag[0], int(tag[1:])
    path = run / arm / f'step{step}.pt'
    sha = digest(path)
    assert sha == path.with_suffix('.sha256').read_text().strip() and sha != SHA
    saved = torch.load(path, map_location='cpu', weights_only=True)
    cfg = saved['cfg']
    assert saved['step'] == step and cfg == read(run / 'audit.json')['recipe'][arm]
    assert cfg['arm'] == arm and cfg['stage1'] == SHA and cfg['seed'] == 1234
    assert cfg['weights'] == (weights().tolist() if arm == 'B' else None)
    assert cfg['trainer'] == digest(HERE / 'train_r53.py') and cfg['helper'] == digest(HERE / 'preflight.py')
    assert cfg['data'] == digest(HERE / 'data.json') and cfg['total'] == 400 and cfg['accum'] == 4
    assert len(saved['order']) == 1600 and hashlib.sha256(json.dumps(saved['order']).encode()).hexdigest() == cfg['order']
    assert saved['scheduler']['last_epoch'] == step and saved['scheduler']['T_max'] == 400
    assert saved['scheduler']['base_lrs'] == [2e-6, 2e-5]
    groups = saved['optimizer']['param_groups']
    assert [len(group['params']) for group in groups] == [64, 11] and all(group['weight_decay'] == .01 for group in groups)
    assert [group['lr'] for group in groups] == saved['scheduler']['_last_lr']
    assert saved['optimizer']['state'] and all(int(item['step']) == step for item in saved['optimizer']['state'].values())
    assert all(saved[key].numel() > 0 for key in ('cpu_rng', 'gpu_rng'))
    state = saved['model']
    fingerprint, size = lora_sha(state)
    assert fingerprint != LORA and size > 0
    return path, dict(sha=sha, lora=fingerprint, lora_entries=size, step=step, cfg=cfg), state


class AdaptedPosterior(Posterior):
    def __init__(self, path, info, state):
        self.t = torch
        self.engine = IndoorSemanticEngine(path, 'i2', 0, rare_ids=(4, 7))
        assert self.engine.checkpoint_sha256 == info['sha'] and self.engine.lora_sha256 == info['lora']
        network = self.engine.model
        network.load_state_dict(state, strict=True)
        assert digest(CKPT) == SHA
        original = torch.load(CKPT, map_location='cpu', weights_only=True)['model']
        assert original.keys() == state.keys() and lora_sha(original)[1] == info['lora_entries']
        for name, value in network.named_parameters():
            if not (name.startswith('decoder.') or '.linear_a_' in name or '.linear_b_' in name):
                assert torch.equal(original[name], value.detach().cpu()), name
        assert not torch.equal(original['decoder.linear_pred.weight'], state['decoder.linear_pred.weight'])
        self.bank = network.memory_bank
        self.original = self.bank.sparse_retriever.retrieve
        self.bank.sparse_retriever.retrieve = self.retrieve
        self.rotate_selected = rotate_selected
        attention = self.bank.sam_model.memory_attention
        attention.register_forward_pre_hook(self.collect, with_kwargs=True)
        assert len(attention.layers) == 4
        for index, layer in enumerate(attention.layers):
            bind_cross_only(layer.cross_attn_image, partial(self.rotate, index))
        self.col = torch.arange(512, device='cuda')
        self.taper = torch.sin((self.col + .5) * (np.pi / 512)).square()


def engine(run, tag):
    path, info, state = checkpoint(run, tag)
    obj = Posterior(path) if tag == 'C0' else AdaptedPosterior(path, info, state)
    network = obj.engine.model
    assert not network.training and not any(param.requires_grad for param in network.parameters())
    loaded = {key: value.cpu() for key, value in network.state_dict().items()}
    assert len(loaded) == 1806 and loaded.keys() == state.keys()
    for name, value in loaded.items():
        assert torch.equal(value, state[name]) and value.dtype == state[name].dtype, name
        assert not value.is_floating_point() or (value.dtype == torch.float32 and torch.isfinite(value).all()), name
    assert lora_sha(loaded)[0] == info['lora'] == obj.engine.lora_sha256
    assert cost(PATH) == (12, 768) and obj.engine.checkpoint_sha256 == info['sha']
    print('PASS engine', tag, info['sha'], info['lora'], len(loaded), flush=True)
    return obj, info


def fit(samples, keep):
    truth = samples['y'][keep]
    valid = truth < 8
    truth = truth[valid]
    assert np.bincount(truth, minlength=8).min() > 0
    features = -samples['x'][keep][valid].astype(float) / 2048
    beta = calib.inverse_temp(features, truth)
    params = {mode: calib.optimize(features, truth, beta, mode) for mode in ('bias', 'affine', 'balanced')}
    offsets = calib.macro_offset((features * beta + calib.design(features) @ params['affine']).round(5), truth)
    return dict(beta=float(beta), macro=offsets.tolist(), **{name: value.tolist() for name, value in params.items()})


def reference(samples):
    with np.load(ARCHIVE / 'samples.npz', allow_pickle=False) as old:
        for name in ('ids', 'y', 'gt_sha'):
            np.testing.assert_array_equal(samples[name], old[name])
        expected = old['x'][:, calib.ARMS.index(PATH)]
        print('C0 quantized values', expected.size, 'mismatches', np.count_nonzero(expected != samples['x']))
        np.testing.assert_array_equal(samples['x'], expected)


def compare_params(params):
    prior = read(ARCHIVE / 'model.json')['params'][PATH]
    assert params.keys() == prior.keys()
    delta = {}
    for key, value in params.items():
        delta[key] = float(np.max(np.abs(np.asarray(value) - prior[key])))
        np.testing.assert_allclose(value, prior[key], atol=1e-6, rtol=1e-6)
    print('C0 parameter max differences', delta)
    return delta


def calibrate(obj, run, tag, folder, info):
    ids = [row['key'] for row in manifest() if row['part'] == 'calib']
    assert len(ids) == 104 and set(ids) == set(read(run / 'audit.json')['groups']['calib'])
    encoded, labels, coords = [], [], []
    for number, key in enumerate(ids, 1):
        assert FILES[key]['split'] == 'calib'
        prob, _, changes = obj.export(load_input(key), PATH)
        assert changes == 0
        index = calib.sample_index(key)
        coords.append(index)
        encoded.append(np.rint(-calib.encode(prob.reshape(8, -1)[:, index].T) * 2048).astype(np.uint16))
        labels.append(load_input(key, True).ravel()[index])
        if number % 20 == 0 or number == len(ids):
            print(tag, 'calib', number, flush=True)
    data = dict(ids=np.array(ids), x=np.stack(encoded), y=np.stack(labels), coords=np.stack(coords),
                gt_sha=np.array([FILES[key]['label'] for key in ids]))
    with (folder / 'samples.npz').open('xb') as stream:
        np.savez_compressed(stream, **data)
    if tag == 'C0':
        reference(data)
    else:
        with np.load(run / 'C0/samples.npz', allow_pickle=False) as old:
            for key in ('ids', 'coords', 'y', 'gt_sha'):
                np.testing.assert_array_equal(old[key], data[key])
    near = read(run / 'audit.json')['near']
    flagged = {key for rule in near.values() for left, right, _ in rule['review_pairs'] for key in (left, right)}
    keep = np.array([key not in flagged for key in ids])
    assert keep.sum() == 103
    params = fit(data, slice(None))
    differences = compare_params(params) if tag == 'C0' else None
    result = dict(tag=tag, checkpoint=info, layout=layout(PATH), modes=MODES, primary='balanced',
                  params=params, samples=digest(folder / 'samples.npz'), reference_delta=differences,
                  omit=sorted(set(ids) & flagged), sensitivity=fit(data, keep))
    save(folder / 'model.json', result)
    return result


def decide(folder, key, prob, raw, params, sensitivity):
    values = calib.encode(prob.reshape(8, -1).T.copy())
    design = calib.design(values)

    def hard(method, model):
        logits = values * np.float32(model['beta']) + design @ np.asarray(model[method], np.float32)
        if method == 'affine':
            logits += np.asarray(model['macro'], np.float32)
        assert np.isfinite(logits).all()
        return logits.argmax(1).astype(np.uint8).reshape(512, 1024)

    images = [raw, hard('affine', params), hard('balanced', params)]
    if sensitivity is not None:
        images.append(hard('balanced', sensitivity))
    path = folder / (key + '.npz')
    with path.open('xb') as stream:
        np.savez_compressed(stream, pred=np.stack(images))
    return dict(key=key, rgb=FILES[key]['image'], sha=digest(path))


def predict(run, tag, part):
    assert __debug__ and run.parent == R / 'runs/r53' and part in ('val', 'heldout')
    check_space(run)
    folder = run / tag
    if part == 'heldout':
        assert tag in ('C0', 'A400', 'B400') and read(run / 'gate400.json')['action'] == 'heldout'
        lock = read(run / 'heldout_lock.json')
        assert lock['models'][tag] == digest(folder / 'model.json') and lock['predict'] == digest(Path(__file__))
        ids = [row['key'] for row in manifest() if row['part'] == 'heldout']
    else:
        folder.mkdir(exist_ok=False)
        ids = list(read(run / 'audit.json')['groups']['val'])
    obj, info = engine(run, tag)
    if part == 'val':
        model = calibrate(obj, run, tag, folder, info)
    else:
        model = read(folder / 'model.json')
        assert info == model['checkpoint'] and digest(folder / 'samples.npz') == model['samples']
    out = folder / part
    out.mkdir(exist_ok=False)
    pending, records = [], []
    with ThreadPoolExecutor(3) as pool:
        for number, key in enumerate(ids, 1):
            assert FILES[key]['split'] == part
            check_space(run)
            prob, raw, diff = obj.export(load_input(key), PATH)
            assert diff == 0
            pending.append(pool.submit(decide, out, key, prob, raw, model['params'],
                                       model['sensitivity'] if part == 'val' else None))
            if len(pending) >= 5:
                records.append(pending.pop(0).result())
            if number % 20 == 0 or number == len(ids):
                print(tag, part, number, flush=True)
        records.extend(job.result() for job in pending)
    assert [row['key'] for row in records] == ids
    save(folder / f'{part}.json', dict(model=digest(folder / 'model.json'), predict=digest(Path(__file__)),
                                     tag=tag, part=part, records=records, peak_gib=torch.cuda.max_memory_allocated()/2**30))
    print('SEALED', tag, part, len(records))


def test_fit():
    with np.load(ARCHIVE / 'samples.npz', allow_pickle=False) as old:
        samples = {key: old[key] for key in ('ids', 'gt_sha', 'y')}
        samples['x'] = old['x'][:, calib.ARMS.index(PATH)]
    reference(samples)
    compare_params(fit(samples, slice(None)))


if __name__ == '__main__':
    if sys.argv[1:] == ['test']:
        test_fit()
    else:
        predict(Path(sys.argv[1]).resolve(), *sys.argv[2:])