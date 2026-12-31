"""R53 locked stage runner and event-driven log viewer on the experiment host."""
from pathlib import Path
from importlib import metadata
import ctypes
import hashlib
import math
import os
import platform
import re
import shutil
import struct
import subprocess
import sys
import time
import traceback

from r53_jobs import ROOT, HERE, PYTHON, ENV, read, save, gpu_batch, job
from r53_score import verify, compare, TAGS
from round13_transfer import digest, STAGE1, LORA, sources


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(run):
    assert __debug__ and platform.system() == 'Linux' and hasattr(ctypes.CDLL(None), 'inotify_init1')
    for name in ('checkA', 'checkB', 'C0', 'scoreC0', 'singleA', 'singleB', 'dryA', 'dryB'):
        assert read(run / 'jobs' / name / 'end.json')['code'] == 0
    assert not read(run / 'pilot.json')['use_parallel']
    audit = read(run / 'audit.json')
    assert audit['checkpoint'] == STAGE1 and audit['lora'] == LORA and audit['cpu_resume'] == 'PASS'
    assert audit['recipe']['A']['order'] == audit['recipe']['B']['order']
    values, _, ids, _ = verify(run, 'C0', 'val')
    assert len(ids) == 104 and all(values['balanced'][key]['valid'] > 0 for key in ('sofa', 'window'))
    for line in (HERE / 'setup.sha256').read_text().splitlines():
        expected, name = line.split()
        assert sha(HERE / name) == expected
    job(run, 'tests', 'r53_stats.py')
    job(run, 'data', 'prepare_span8.py', '--check')
    gpu_batch(run, 'smoke', [('smoke', 'preflight.py', '--gpu-smoke')])
    paths = list(HERE.glob('*')) + [run / 'audit.json', run / 'pilot.json', run / 'C0/val_scores.json']
    paper = ROOT / 'scripts/paper'
    paths.extend(paper / f'{name}.py' for name in ('round13_indoor', 'round13_transfer', 'round13_transfer_score',
                                                 'round9_verify', 'round9_i2_rope', 'round47_cvrg'))
    paths.extend((ROOT / 'scripts/piers').glob('indoor_*.py'))
    paths.extend((ROOT / 'results/indoor_matched20261112/training').glob('split_*.jsonl'))
    paths.extend(ROOT / 'results/round13/transfer' / name for name in ('model.json', 'samples.npz', 'protocol.json'))
    paths.extend(ROOT / 'third_party/effective_omnisam' / name for name in ('dataset/Stanford360Span8.py', 'model/model.py'))
    snapshot = run / 'snapshot'
    snapshot.mkdir(exist_ok=False)
    hashes = {}
    for path in paths:
        if path.is_dir():
            continue
        key = str(path.relative_to(ROOT))
        target = snapshot / key
        target.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(path, target)
        hashes[key] = sha(path)
        assert hashes[key] == sha(target)
    hardware = subprocess.check_output(['nvidia-smi', '--query-gpu=name,driver_version,memory.total',
                                        '--format=csv,noheader'], text=True).strip()
    assert 'A800' in hardware and shutil.disk_usage(run).free > 6 * 2**30
    save(run / 'environment.json', dict(executable=sys.executable, python=sys.version, os=platform.platform(),
                                       gpu=hardware, threads=ENV, packages={d.name: d.version for d in metadata.distributions()}))
    save(run / 'protocol.json', dict(run=run.name, seed=1234, sources=sources(), files=hashes, stage1=STAGE1,
              lora=LORA, primary='balanced B-C0', train=audit['recipe'], train_parallel=False, prediction_parallel=True,
              schedule=[200, 400], angle='c4_index', history_tokens=64, step_threshold=.005, alarms=16,
              optimizer='AdamW', lr=[2e-6, 2e-5], decay=.01, cosine=400, clip=1., rank=4, frame_idx=0,
              windows=18, text=False, bootstrap=10000, expected_regions=68, environment=sha(run / 'environment.json')))
    save(run / 'lock.json', dict(protocol=sha(run / 'protocol.json'), time=time.time()))
    check(run)
    print('PREFLIGHT PASS', run, 'files', len(hashes), 'C0 balanced', values['balanced']['miou'])


def check(run):
    assert read(run / 'lock.json')['protocol'] == sha(run / 'protocol.json')
    protocol = read(run / 'protocol.json')
    assert protocol['sources'] == sources() and protocol['environment'] == sha(run / 'environment.json')
    for key, expected in protocol['files'].items():
        assert sha(ROOT / key) == expected == sha(run / 'snapshot' / key), key
    assert shutil.disk_usage(run).free > 5 * 2**30


def train(run, step):
    check(run)
    if step == 400:
        assert compare(run, 200, write=False)['action'] == 'resume_400'
    else:
        assert step == 200 and not any((run / arm).exists() for arm in 'AB')
        verify(run, 'C0', 'val')
    for arm in 'AB':
        check(run)
        tag = arm + str(step)
        name = 'train' + tag
        task = (name, 'train_r53.py', '--arm', arm, '--run', run.name, '--until', step)
        result, _ = gpu_batch(run, name, [task])
        rows = result[0]
        assert [row['updates'] for row in rows] == list(range(step - 199, step + 1))
        assert all(math.isfinite(row['loss']) and math.isfinite(row['grad']) for row in rows)
        for row in rows:
            factor = (1 + math.cos(math.pi * (row['step'] - 1) / 400)) / 2
            assert all(math.isclose(actual, base * factor, rel_tol=1e-9) for actual, base in zip(row['lr'], [2e-6, 2e-5]))
        path = run / arm / f'step{step}.pt'
        assert sha(path) == path.with_suffix('.sha256').read_text().strip()
        print('CHECKPOINT', tag, sha(path), flush=True)
    check(run)
    gpu_batch(run, f'val{step}', [('val' + arm + str(step), 'r53_predict.py', run, arm + str(step), 'val') for arm in 'AB'])
    job(run, f'score{step}', 'r53_score.py', run, step)
    decision = compare(run, step, write=False)
    print('DECISION', decision, flush=True)
    return decision['action']


def heldout(run):
    check(run)
    assert compare(run, 400, write=False)['action'] == 'heldout'
    save(run / 'heldout_lock.json', dict(models={tag: digest(run / tag / 'model.json') for tag in TAGS},
                  predict=digest(HERE / 'r53_predict.py'), protocol=sha(run / 'protocol.json'),
                  gate=sha(run / 'gate400.json'), configs={tag: read(run / tag / 'model.json')['checkpoint'] for tag in TAGS}))
    gpu_batch(run, 'heldout', [('blind' + tag, 'r53_predict.py', run, tag, 'heldout') for tag in TAGS])
    job(run, 'seal', 'r53_score.py', run, 'seal')


def finish(run, action):
    check(run)
    assert action in ('retain_C0', 'early_stop', 'heldout')
    if action == 'heldout':
        assert read(run / 'heldout_seal.json') == {tag: sha(run / tag / 'heldout.json') for tag in TAGS}
    for name in ['C0', 'A200', 'B200'] + ([] if action == 'early_stop' else ['A400', 'B400']):
        verify(run, name, 'val')
        if name != 'C0':
            path = run / name[0] / f'step{name[1:]}.pt'
            assert sha(path) == path.with_suffix('.sha256').read_text().strip()
    assert all(read(path)['code'] == 0 for path in (run / 'jobs').glob('*/end.json'))
    os.sync()
    save(run / 'gpu_done.json', dict(action=action, time=time.time(), remaining=shutil.disk_usage(run).free))
    os.sync()
    print('GPU_SAFE', action, flush=True)


def execute(run):
    code = 1
    try:
        action = train(run, 200)
        if action == 'resume_400':
            action = train(run, 400)
        if action == 'heldout':
            heldout(run)
        finish(run, action)
        code = 0
    except BaseException:
        traceback.print_exc()
        raise
    finally:
        save(run / 'supervisor_end.json', dict(code=code, end=time.time()))


def follow(run, milestone):
    path = run / 'supervisor.log'
    libc = ctypes.CDLL(None, use_errno=True)
    events = libc.inotify_init1(0)
    assert events >= 0 and libc.inotify_add_watch(events, os.fsencode(path), 2 | 8) >= 0
    print('Monitoring', read(run / 'supervisor.json')['pid'], flush=True)
    if (run / 'supervisor_end.json').exists():
        print(path.read_text()[-1600:])
    else:
        with path.open() as stream:
            while True:
                for line in stream:
                    if any(key in line for key in ('PROFILE', 'CHECKPOINT', 'DECISION', 'GPU_SAFE', 'exit', 'peak GiB', 'PASS')):
                        print(line.rstrip(), flush=True)
                    if milestone in line:
                        return
                batch = os.read(events, 65536)
                if any(mask & 8 for _, mask, _, _ in struct.iter_unpack('iIII', batch)):
                    print(stream.read())
                    break
    assert read(run / 'supervisor_end.json')['code'] == 0, (run / 'supervisor.err').read_text()[-1500:]


def main():
    assert sys.executable == PYTHON and __debug__ and Path.cwd() == ROOT
    name, stage, *args = sys.argv[1:]
    assert re.fullmatch('indoor_[0-9]{8}_[0-9]{6}', name)
    run = ROOT / 'runs/r53' / name
    if stage == 'prepare':
        prepare(run)
    elif stage == 'start':
        check(run)
        with (run / 'supervisor.log').open('x') as out, (run / 'supervisor.err').open('x') as err:
            worker = subprocess.Popen([PYTHON, '-B', '-u', __file__, name, 'execute'], start_new_session=True,
                                      env={**os.environ, **ENV}, stdin=subprocess.DEVNULL, stdout=out, stderr=err)
            save(run / 'supervisor.json', dict(pid=worker.pid, start=time.time(), command=worker.args))
        print('Started supervisor', worker.pid, flush=True)
        follow(run, 'PROFILE trainA200')
    elif stage == 'execute':
        execute(run)
    elif stage == 'follow':
        follow(run, args[0] if args else 'SUPERVISOR_ENDED')
    else:
        raise ValueError(stage)


if __name__ == '__main__':
    main()