"""Replay R53 from public, per-image counts with NumPy only. No inference."""
import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
import math
from pathlib import Path

import numpy as np

from round53.r53_stats import MODES, PAIRS, RARE, gate, metrics, selftest

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'results/round53'
HOST = ROOT / 'scripts/paper/round53'
TAGS = ('C0', 'A200', 'B200', 'A400', 'B400')
ALL = (*MODES, 'balanced_calib103')
CLASSES = ('ceiling', 'chair', 'door', 'floor', 'sofa', 'table', 'wall', 'window')


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(name):
    return json.loads((OUT / name).read_bytes())


def rows(name):
    with (OUT / 'tables' / (name + '.csv')).open(encoding='utf8', newline='') as f:
        return list(csv.DictReader(f))


def check_row(record, **expected):
    for key, value in expected.items():
        actual = record[key]
        if value is None:
            ok = actual == ''
        elif isinstance(value, str):
            ok = actual == value
        else:
            ok = math.isclose(float(actual), value, rel_tol=0, abs_tol=1e-12)
        assert ok, (key, actual, value)


def read_inputs():
    manifest = (OUT / 'SHA256SUMS').read_text(encoding='utf8').splitlines()
    entries = {line[66:]: line[:64] for line in manifest}
    paths = [p for p in OUT.rglob('*') if p.is_file() and p.name != 'SHA256SUMS']
    paths += list(HOST.glob('*.py')) + [Path(__file__).resolve()]
    assert len(entries) == len(manifest) == len(paths)
    for path in paths:
        assert entries[path.relative_to(ROOT).as_posix()] == digest(path), path
    protocol = read('protocol.json')
    assert read('lock.json')['protocol'] == digest(OUT / 'protocol.json')
    assert protocol['primary'] == 'balanced B-C0' and protocol['schedule'] == [200, 400]
    assert protocol['step_threshold'] == .005 and protocol['alarms'] == 16
    assert not protocol['text'] and protocol['angle'] == 'c4_index'
    assert protocol['train']['A']['order'] == protocol['train']['B']['order']
    for key, value in protocol['files'].items():
        if key.startswith('runs/r53_setup/'):
            p = OUT / 'data.json' if key.endswith('/data.json') else HOST / Path(key).name
            if p.suffix not in ('.py', '.json'):
                continue  # Non-public session logs, original notes and setup checksums.
        elif key.startswith('runs/r53/'):
            p = OUT / Path(key).relative_to('runs/r53/' + protocol['run'])
        else:
            p = ROOT / key
        assert digest(p) == value, key
    data, audit = read('data.json'), read('audit.json')
    assert Counter(x['split'] for x in data['files'].values()) == dict(fit=832, calib=104, val=104, heldout=373)
    assert len({x['image'] for x in data['files'].values()}) == 1413
    assert audit['recipe'] == protocol['train'] and audit['checkpoint'] == protocol['stage1']
    assert all(len(audit['groups'][k]) == n for k, n in [('fit',832), ('calib',104), ('val',104), ('heldout',373)])
    return data, audit['groups']['val']


def verify_counts(data, groups):
    hist, scores = {}, {}
    checkpoints = rows('checkpoints')
    assert len(checkpoints) == len(TAGS)
    ids = list(groups)
    class_totals = None
    for tag in TAGS:
        folder = OUT / tag
        model, record, report = [read(f'{tag}/{key}.json') for key in ('model', 'val', 'val_scores')]
        assert tag == model['tag'] == report['tag'] == record['tag']
        assert record['model'] == digest(folder / 'model.json')
        assert record['predict'] == digest(HOST / 'r53_predict.py') and record['part'] == 'val'
        assert report['predictions'] == digest(folder / 'val.json')
        assert report['counts'] == digest(folder / 'val_counts.npz')
        assert model['primary'] == 'balanced' and model['modes'] == list(MODES)
        check_row(next(x for x in checkpoints if x['tag'] == tag),
                  **{k: model['checkpoint'][k] for k in ('sha','lora','step')})
        if tag == 'C0':
            assert max(model['reference_delta'].values()) == 0
        assert [r['key'] for r in record['records']] == ids
        assert all(r['rgb'] == data['files'][r['key']]['image'] for r in record['records'])
        assert {k for k,v in data['files'].items() if v['split'] == 'val'} == set(ids)
        with np.load(folder / 'val_counts.npz', allow_pickle=False) as z:
            assert z['ids'].tolist() == ids and z['groups'].tolist() == list(groups.values())
            assert z['gt_sha'].tolist() == [data['files'][k]['label'] for k in ids]
            assert z['modes'].tolist() == list(ALL)
            x = z['hist']
        assert x.shape == (104,4,8,8) and x.dtype.kind == 'i' and x.min() >= 0
        if class_totals is None:
            class_totals = x[:,0].sum(2)
            assert class_totals.sum(0).tolist() == data['counts']['val']
        assert (x.sum(3) == class_totals[:,None]).all()
        scores[tag] = {}
        for j, mode in enumerate(ALL):
            hist[tag,mode] = x[:,j]
            scores[tag][mode] = metrics(x[:,j])
        assert scores[tag] == report['scores'], tag
        s = scores[tag]['balanced']
        print(f"{tag:4}  mIoU {100*s['miou']:.3f}%  rare {100*s['rare']:.3f}%  "
              f"alarms {s['sofa']['alarms']}/74, {s['window']['alarms']}/54")
    return ids, hist, scores


def verify_tables(ids, hist, scores):
    summaries = rows('val')
    images = rows('val_images')
    assert len(summaries) == len({(r['tag'],r['mode']) for r in summaries}) == 20
    assert len(images) == len({(r['tag'],r['mode'],r['id']) for r in images}) == 2080
    for row in summaries:
        s = scores[row['tag']][row['mode']]
        check_row(row, n=len(ids), **{k:s[k] for k in ('miou','rare','accuracy')}, **dict(zip(CLASSES,s['iou'])))
        for name in RARE:
            check_row(row, **{name+'_'+k:v for k,v in s[name].items()})
    index = {k:i for i,k in enumerate(ids)}
    for row in images:
        c = hist[row['tag'],row['mode']][index[row['id']]]
        check_row(row, valid=c.sum(), correct=c.trace(), miou_empty_zero=metrics(c[None])['miou'])
        for name, i in RARE.items():
            gt, pred = c[i].sum(), c[:,i].sum()
            check_row(row, **{name+'_gt':gt, name+'_pred':pred, name+'_tp':c[i,i],
                             name+'_absent_alarm':int(pred >= 16) if not gt else None})
    deltas = rows('val_deltas')
    assert len(deltas) == len({(r['step'],r['pair'],r['mode']) for r in deltas}) == 24
    for step, action in [(200,'resume_400'), (400,'retain_C0')]:
        tags = {'C0':'C0', 'A':f'A{step}', 'B':f'B{step}'}
        s = {arm:scores[t] for arm,t in tags.items()}
        result = gate(step, s)
        assert result['action'] == action
        result['inputs'] = {t:digest(OUT / t / 'val_scores.json') for t in tags.values()}
        result['delta_pp'] = {m:{a+'-'+b:100*(s[a][m]['miou']-s[b][m]['miou'])
                                 for a,b in PAIRS} for m in ALL}
        assert result == read(f'gate{step}.json')
        for row in (r for r in deltas if int(r['step']) == step):
            a,b = row['pair'].split('-')
            m = row['mode']
            new, old = s[a][m], s[b][m]
            check_row(row, **{k+'_pp':100*(new[k]-old[k]) for k in ('miou','rare','accuracy')})
            for name,i in RARE.items():
                after, before = hist[tags[a],m], hist[tags[b],m]
                absent = before[:,i,:].sum(1) == 0
                x,y = [c[absent,:,i].sum(1) >= 16 for c in (after,before)]
                check_row(row, **{name+'_new':(x & ~y).sum(), name+'_withdrawn':(y & ~x).sum(),
                                  name+'_iou_pp':100*(new['iou'][i]-old['iou'][i]),
                                  name+'_area_pp':100*(new[name]['area']-old[name]['area'])})
        print(step, action)


def verify_runtime():
    train = rows('training')
    for arm in 'AB':
        arm_rows = [r for r in train if r['arm'] == arm]
        assert [int(r['step']) for r in arm_rows] == list(range(1,401))
        assert all(math.isfinite(float(r['loss'])) and math.isfinite(float(r['gradient_norm'])) for r in arm_rows)
    samples = rows('gpu_samples')
    for stage, stats in read('tables/timing.json')['stages'].items():
        records = [r for r in samples if r['stage'] == stage]
        assert len(records) == stats['samples']
        assert math.isclose(np.mean([float(r['util_pct']) for r in records]), stats['mean_util'])
        assert max(float(r['memory_MiB']) for r in records) == stats['peak_mib']
    util = [int(r['util_pct']) for r in samples if r['stage'].startswith('train')]
    print(f'Training: {len(train)} updates, {len(util)} GPU samples, mean utilization {np.mean(util):.2f}%')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['verify'])
    parser.parse_args()
    if not __debug__:
        raise SystemExit('Run without -O so validation checks are enabled.')
    selftest()
    inputs, names = read_inputs()
    verify_tables(*verify_counts(inputs, names))
    verify_runtime()
    print('PASS R53 public replay. Area5 was not scored.')
