"""Read-only SPAN8 checks and CPU optimizer round-trip before C0 validation."""
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
from pathlib import Path
import io
import json
import sys

import numpy as np
import torch

from preflight import R, DATA, HERE, CKPT, SHA, init
from indoor_matched_semantic import lora_sha
from round13_transfer import LORA, STAGE1, digest, read, save, manifest, sources
from round13_transfer_score import split, model
from round47_cvrg import inspect_image, nearest

ARCHIVE = R / 'results/round13/transfer'


def roundtrip():
    def make():
        layer = torch.nn.Linear(2, 1)
        optimizer = torch.optim.AdamW([dict(params=[layer.weight], lr=2e-6),
                                       dict(params=[layer.bias], lr=2e-5)], weight_decay=.01)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=400)
        return layer, optimizer, scheduler

    def update(layer, optimizer, scheduler):
        optimizer.zero_grad(set_to_none=True)
        layer(torch.rand(4, 2)).square().mean().backward()
        torch.nn.utils.clip_grad_norm_(layer.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()

    torch.manual_seed(1234)
    layer, optimizer, scheduler = make()
    for _ in range(200):
        update(layer, optimizer, scheduler)
    stream = io.BytesIO()
    torch.save(dict(model=layer.state_dict(), optimizer=optimizer.state_dict(),
                    scheduler=scheduler.state_dict(), cpu_rng=torch.get_rng_state()), stream)
    update(layer, optimizer, scheduler)
    stream.seek(0)
    saved = torch.load(stream, map_location='cpu', weights_only=True)
    clone, opt, sched = make()
    clone.load_state_dict(saved['model'], strict=True)
    opt.load_state_dict(saved['optimizer'])
    sched.load_state_dict(saved['scheduler'])
    torch.set_rng_state(saved['cpu_rng'])
    update(clone, opt, sched)
    assert sched.last_epoch == 201 and sched.get_last_lr() == scheduler.get_last_lr()
    assert all(torch.equal(left, right) for left, right in zip(layer.parameters(), clone.parameters()))
    print('PASS CPU checkpoint 200 -> 201 matches uninterrupted')


def audit(run):
    assert run.parent == R / 'runs/r53' and not run.exists()
    run.mkdir(parents=True, exist_ok=False)
    roundtrip()
    torch.set_num_threads(2)
    network, adapters, decoder = init('cpu')
    assert digest(CKPT) == SHA == STAGE1 and len(network.state_dict()) == 1806
    assert len(adapters) == 64 and len(decoder) == 11 and lora_sha(network.state_dict())[0] == LORA
    assert read(ARCHIVE / 'protocol.json')['sources'] == sources()
    rows = manifest()
    assert rows == read(ARCHIVE / 'protocol.json')['rows']
    model(ARCHIVE, rows[:104])
    files = read(HERE / 'data.json')['files']
    splits = {part: split(part) for part in ('fit', 'calib', 'val', 'heldout')}
    assert list(map(len, splits.values())) == [832, 104, 104, 373]
    groups = {}
    for part, records in splits.items():
        groups[part] = {row['id']: row['area'] + '_' + row['id'].split('_', 2)[2].split('_frame_')[0]
                        for row in records}
        assert all(files[key]['split'] == part for key in groups[part])
    assert len({key.split('_')[1] for key in files}) == len(files) == 1413
    for part, name in [('calib', 'samples'), ('heldout', 'paired')]:
        with np.load(ARCHIVE / (name + '.npz'), allow_pickle=False) as archive:
            ids = archive['ids'].tolist()
            assert ids == [row['key'] for row in rows if row['part'] == part]
            assert set(ids) == set(groups[part])
            assert archive['gt_sha'].tolist() == [files[key]['label'] for key in ids]
            if part == 'heldout':
                assert archive['groups'].tolist() == [groups[part][key] for key in ids]
                assert len(set(groups[part].values())) == 68
    overlap = {}
    for left, right in combinations(groups, 2):
        shared = set(groups[left].values()) & set(groups[right].values())
        overlap[left + ':' + right] = dict(names=len(shared),
            left=sum(name in shared for name in groups[left].values()),
            right=sum(name in shared for name in groups[right].values()))
    print('PASS 477 label hashes, region/name overlaps', overlap)
    keys = sorted(files)
    with ThreadPoolExecutor(8) as pool:
        images = list(pool.map(inspect_image, [DATA / 'images' / (key + '.png') for key in keys]))
    assert len({row[1] for row in images}) == 1413
    near = {}
    for index, name in [(3, 'full'), (4, 'center')]:
        signatures = [(key, row[index]) for key, row in zip(keys, images)]
        near[name] = nearest(signatures, signatures, True, .90)
        print(name, near[name]['max_correlation'], 'flagged', len(near[name]['review_pairs']))
    result = dict(groups=groups, overlap=overlap, near=near, cutoff=.90, unique_pixels=len(images),
                  rgb_historical=1309, label_historical=477, checkpoint=SHA, lora=LORA,
                  trainable=[name for name, _ in adapters + decoder], cpu_resume='PASS',
                  recipe={arm: json.loads((HERE / f'dry{arm}.log').read_text().splitlines()[0]) for arm in 'AB'})
    save(run / 'audit.json', result)
    print('PASS R53 input audit', run)


if __name__ == '__main__':
    audit(Path(sys.argv[1]).resolve())