"""Generate R53 tables from immutable counts without opening any labels."""
from pathlib import Path
import csv
import json
import statistics
import sys

import numpy as np

from r53_jobs import ROOT, read, save, gpu_rows
from r53_stats import MODES, PAIRS, RARE, metrics
from r53_score import verify, SENS
from round13_transfer import CLASSES


def table(path, rows):
    with path.open('x', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def collect(run, part, tags):
    summaries, images, data = [], [], {}
    for tag in tags:
        scores, hist, ids, groups = verify(run, tag, part)
        for index, mode in enumerate([*MODES, SENS] if part == 'val' else MODES):
            result = scores[mode]
            data[tag, mode] = hist[:, index]
            row = dict(split=part, tag=tag, mode=mode, n=len(ids), miou=result['miou'],
                       rare=result['rare'], accuracy=result['accuracy'])
            row.update(dict(zip(CLASSES, result['iou'])))
            for name in RARE:
                row.update({name + '_' + key: value for key, value in result[name].items()})
            summaries.append(row)
            for key, group, counts in zip(ids, groups, hist[:, index]):
                record = dict(split=part, tag=tag, mode=mode, id=key, group=group, valid=int(counts.sum()),
                              correct=int(counts.trace()), miou_empty_zero=metrics(counts[None])['miou'])
                for name, label in RARE.items():
                    support = int(counts[label].sum())
                    prediction = int(counts[:, label].sum())
                    record.update({name + '_gt': support, name + '_pred': prediction,
                                   name + '_tp': int(counts[label, label]),
                                   name + '_absent_alarm': int(prediction >= 16) if not support else None})
                images.append(record)
    return summaries, images, data, ids


def comparisons(part, step, data, ids):
    tags = {'C0': 'C0', 'A': f'A{step}', 'B': f'B{step}'}
    rows, examples = [], []
    for left, right in PAIRS:
        for mode in ([*MODES, SENS] if part == 'val' else MODES):
            after = data[tags[left], mode]
            before = data[tags[right], mode]
            assert np.array_equal(after.sum(2), before.sum(2))
            new, old = metrics(after), metrics(before)
            record = dict(split=part, step=step, pair=left + '-' + right, mode=mode)
            for key in ('miou', 'rare', 'accuracy'):
                record[key + '_pp'] = 100 * (new[key] - old[key])
            for name, label in RARE.items():
                absent = before[:, label].sum(1) == 0
                new_alarm = after[absent, :, label].sum(1) >= 16
                old_alarm = before[absent, :, label].sum(1) >= 16
                record[name + '_iou_pp'] = 100 * (new['iou'][label] - old['iou'][label])
                record[name + '_new'] = int((new_alarm & ~old_alarm).sum())
                record[name + '_withdrawn'] = int((~new_alarm & old_alarm).sum())
                record[name + '_area_pp'] = (100 * (new[name]['area'] - old[name]['area'])
                                             if old[name]['area'] is not None else None)
            rows.append(record)
            if mode != 'balanced':
                continue
            net = np.trace(after - before, axis1=1, axis2=2)
            for kind, order in [('gain', np.argsort(-net)), ('loss', np.argsort(net))]:
                for index in order[:3]:
                    if (kind == 'gain' and net[index] <= 0) or (kind == 'loss' and net[index] >= 0):
                        continue
                    example = dict(split=part, step=step, comparison=left+'-'+right, kind=kind, id=ids[index],
                                   valid=int(before[index].sum()), net_correct=int(net[index]))
                    for name, label in RARE.items():
                        example[name + '_truth'] = int(before[index, label].sum())
                        for key, hist in [('before', before), ('after', after)]:
                            example[name + '_pred_' + key] = int(hist[index, :, label].sum())
                            example[name + '_tp_' + key] = int(hist[index, label, label])
                    examples.append(example)
    return rows, examples


def timing(run):
    jobs = run / 'jobs'
    stages = {}
    for path in sorted(jobs.glob('*.csv')):
        info = read(path.with_suffix('.json'))
        samples = gpu_rows(path)
        duration = info['end'] - info['start']
        item = dict(wall_s=duration, samples=len(samples), mean_util=statistics.mean(row[0] for row in samples),
                    peak_mib=max(row[1] for row in samples))
        if path.stem.startswith('train'):
            rows = read(jobs / path.stem / 'end.json')['steps']
            assert len(rows) == 200
            seconds = sum(row['s'] for row in rows)
            item.update(updates=len(rows), update_seconds=seconds, updates_s=len(rows)/seconds,
                        wait_per_step=statistics.mean(row['data_wait'] for row in rows),
                        peak_allocated_gib=max(row['peak_GiB'] for row in rows),
                        loss_first=row_loss(rows[0]), loss_last=row_loss(rows[-1]))
        stages[path.stem] = item
    return dict(stages=stages, training_wall_s=sum(value['wall_s'] for key, value in stages.items() if key.startswith('train')),
                gpu_stage_wall_s=sum(value['wall_s'] for value in stages.values()),
                supervisor_wall_s=read(run / 'gpu_done.json')['time'] - read(run / 'supervisor.json')['start'])


def row_loss(row):
    return float(row['loss'])


def main(run):
    assert run.parent == ROOT / 'runs/r53'
    result = read(run / 'gpu_done.json')['action']
    steps = [200] if result == 'early_stop' else [200, 400]
    tags = ['C0'] + [arm+str(step) for step in steps for arm in 'AB']
    out = run / 'tables'
    out.mkdir(exist_ok=False)
    for part in (['val', 'heldout'] if result == 'heldout' else ['val']):
        rows, images, data, ids = collect(run, part, tags if part == 'val' else ['C0', 'A400', 'B400'])
        table(out / f'{part}.csv', rows)
        table(out / f'{part}_images.csv', images)
        deltas, cases = [], []
        for step in (steps if part == 'val' else [400]):
            changes, examples = comparisons(part, step, data, ids)
            deltas.extend(changes)
            cases.extend(examples)
        table(out / f'{part}_deltas.csv', deltas)
        table(out / f'{part}_cases.csv', cases)
        for row in rows:
            print(part, row['tag'], row['mode'], *[row[field] for field in ('miou', 'rare', 'accuracy', 'sofa', 'window',
                  'sofa_alarms', 'sofa_area', 'window_alarms', 'window_area')])
    table(out / 'checkpoints.csv', [dict(tag=tag, **{key: value for key, value in read(run / tag / 'model.json')['checkpoint'].items()
                                                    if key in ('sha', 'lora', 'step')}) for tag in tags])
    usage = timing(run)
    save(out / 'timing.json', usage)
    print(json.dumps(usage, indent=2))
    commands = sorted([read(path) for path in (run / 'jobs').glob('*/start.json')], key=lambda row: row['start'])
    with (out / 'commands.jsonl').open('x') as stream:
        for row in commands:
            stream.write(json.dumps(row) + '\n')


if __name__ == '__main__':
    main(Path(sys.argv[1]).resolve())