"""Detached R53 workers. All logs and status files are created exclusively."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import csv
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PYTHON = '/root/autodl-tmp/piers-v6/bin/python'
ENV = dict(OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', PYTHONUNBUFFERED='1')


def read(path):
    return json.loads(path.read_bytes())


def save(path, record):
    with path.open('x') as stream:
        json.dump(record, stream, indent=2, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())


def gpu_rows(path):
    with path.open() as stream:
        return [[float(number.strip()) for number in row[1:]] for row in csv.reader(stream) if len(row) == 4]


def job(run, name, script, *args):
    folder = run / 'jobs' / name
    folder.mkdir(exist_ok=False, parents=True)
    command = [PYTHON, '-B', '-u', str(HERE / script), *map(str, args)]
    start = time.time()
    steps = []
    with (folder / 'stdout.log').open('x') as out, (folder / 'stderr.log').open('x') as err:
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=err, stdin=subprocess.DEVNULL,
                                   text=True, bufsize=1, env={**os.environ, **ENV}, start_new_session=True)
        save(folder / 'start.json', dict(pid=process.pid, start=start, command=command, env=ENV))
        print(name, 'pid', process.pid, flush=True)
        for line in process.stdout:
            out.write(line)
            out.flush()
            if line.startswith('{"step":'):
                row = json.loads(line)
                row['time'] = time.time()
                steps.append(row)
                if shutil.disk_usage(run).free < 4.5 * 2**30:
                    process.terminate()
                    print('STOP disk reserve', name, flush=True)
                if len(steps) == 30:
                    duration = sum(item['s'] for item in steps)
                    samples = gpu_rows(run / 'jobs' / (name + '.csv'))
                    active = samples[-max(1, int(duration)):]
                    stats = dict(updates_s=30 / duration, seconds_step=duration / 30,
                                 wait_step=sum(item['data_wait'] for item in steps) / 30,
                                 mean_util=statistics.mean(item[0] for item in active),
                                 peak_mib=max(item[1] for item in active), sampled=len(active))
                    save(folder / 'first30.json', stats)
                    print('PROFILE', name, stats, flush=True)
                if len(steps) == 1 or len(steps) % 10 == 0:
                    print(name, row['step'], 'loss', row['loss'], 'seconds', row['s'],
                          'wait', row['data_wait'], 'peak GiB', row['peak_GiB'], flush=True)
            elif line.startswith(('PASS', 'C0 ', 'A200 ', 'B200 ', 'A400 ', 'B400 ', 'SEALED', 'SAVED')):
                print(name, line.strip(), flush=True)
        code = process.wait()
    end = time.time()
    save(folder / 'end.json', dict(code=code, end=end, elapsed=end-start, steps=steps))
    if code != 0:
        raise RuntimeError((name, code, (folder / 'stderr.log').read_text()[-1600:]))
    print(name, 'exit', code, 'seconds', round(end-start, 2), flush=True)
    return steps


def gpu_batch(run, stage, tasks, parallel=True):
    jobs = run / 'jobs'
    jobs.mkdir(exist_ok=True)
    assert shutil.disk_usage(run).free > 5 * 2**30
    active = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader'], text=True)
    assert not active.strip(), active
    path = jobs / f'{stage}.csv'
    start = time.time()
    with path.open('x') as stream, (jobs / f'{stage}.stderr').open('x') as error:
        monitor = subprocess.Popen(['nvidia-smi', '--query-gpu=timestamp,utilization.gpu,memory.used,power.draw',
                                    '--format=csv,noheader,nounits', '-lms', '1000'], stdout=stream, stderr=error)
        try:
            with ThreadPoolExecutor(len(tasks) if parallel else 1) as pool:
                futures = [pool.submit(job, run, *task) for task in tasks]
                result = [future.result() for future in futures]
        finally:
            monitor.terminate()
            monitor.wait()
    samples = gpu_rows(path)
    summary = dict(stage=stage, start=start, end=time.time(), concurrent=parallel and len(tasks)>1,
                   observations=len(samples), peak_mib=max(row[1] for row in samples),
                   mean_util=statistics.mean(row[0] for row in samples))
    print(summary, flush=True)
    save(jobs / f'{stage}.json', summary)
    return result, summary


def pilot(run):
    if not (run / 'jobs/pilot.json').exists():
        gpu_batch(run, 'pilot', [('dry' + arm, 'train_r53.py', '--arm', arm) for arm in 'AB'])
    usage = read(run / 'jobs/pilot.json')
    singles, _ = gpu_batch(run, 'single', [('single' + arm, 'train_r53.py', '--arm', arm) for arm in 'AB'], False)
    serial = 0.
    starts, ends, comparison = [], [], {}
    for arm, solo in zip('AB', singles):
        folder = run / 'jobs' / ('dry' + arm)
        single = run / 'jobs' / ('single' + arm)
        assert read(folder / 'start.json')['env'] == read(single / 'start.json')['env'] == ENV
        assert read(folder / 'end.json')['code'] == 0
        rows = read(folder / 'end.json')['steps']
        assert len(rows) == len(solo) == 1
        row = rows[0]
        initial = (HERE / f'dry{arm}.log').read_text().splitlines()
        prior = next(json.loads(line) for line in initial if line.startswith('{"step":'))
        for trial in (single, folder):
            output = (trial / 'stdout.log').read_text().splitlines()
            assert output[-1].startswith('DRY PASS') and json.loads(output[0]) == json.loads(initial[0])
        fields = ('loss', 'grad', 'lr', 'step', 'updates')
        comparison[arm] = {key: [prior[key], solo[0][key], row[key]] for key in fields}
        assert row['updates'] == solo[0]['updates'] == 0
        serial += solo[0]['s']
        ends.append(row['time'])
        starts.append(row['time'] - row['s'])
    span = max(ends) - min(starts)
    gain = serial / span
    identical = all(solo == concurrent for data in comparison.values() for _, solo, concurrent in data.values())
    decision = dict(serial_batches_s=2 / serial, concurrent_batches_s=2 / span, gain=gain,
                    use_parallel=identical and usage['peak_mib'] < 65000 and gain > 1 and min(ends) > max(starts),
                    identical_loss_grad=identical, overlap=min(ends) - max(starts),
                    historical_solo_concurrent=comparison)
    save(run / 'pilot.json', decision)
    print(decision, flush=True)


def main():
    assert sys.executable == PYTHON and __debug__ and Path.cwd() == ROOT
    name, stage = sys.argv[1:]
    assert re.fullmatch(r'indoor_\d{8}_\d{6}', name)
    run = ROOT / 'runs/r53' / name
    assert (run / 'audit.json').is_file()
    if stage == 'baseline':
        gpu_batch(run, 'baseline', [('C0', 'r53_predict.py', run, 'C0', 'val')])
    elif stage == 'pilot':
        pilot(run)
    else:
        raise ValueError(stage)


if __name__ == '__main__':
    main()