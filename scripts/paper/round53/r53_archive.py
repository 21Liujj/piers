"""Finalize this R53 run on CPU, without modifying the pretraining snapshot."""
import csv
import hashlib
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

from r53_jobs import ENV, HERE, PYTHON, ROOT, read, save
from preflight import CKPT, SHA


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main(run):
    assert run.parent == ROOT / 'runs/r53' and __debug__ and sys.executable == PYTHON
    assert read(run / 'supervisor_end.json')['code'] == 0 and read(run / 'gpu_done.json')['action'] == 'retain_C0'
    assert not list(run.glob('*/heldout*')) and not list(run.rglob('*.partial*'))
    assert digest(CKPT) == SHA and read(run / 'lock.json')['protocol'] == digest(run / 'protocol.json')
    for key, expected in read(run / 'protocol.json')['files'].items():
        assert digest(ROOT / key) == digest(run / 'snapshot' / key) == expected
    logs = run / 'jobs'
    assert {path.parent for path in logs.glob('*/start.json')} == {path.parent for path in logs.glob('*/end.json')}
    assert all(read(path)['code'] == 0 for path in logs.glob('*/end.json'))
    for name, count in [('val', 20), ('val_images', 2080), ('val_deltas', 24), ('checkpoints', 5)]:
        with (run / 'tables' / (name + '.csv')).open() as stream:
            assert len(list(csv.DictReader(stream))) == count
    for tag in ('C0', 'A200', 'B200', 'A400', 'B400'):
        folder = run / tag
        assert len(list((folder / 'val').glob('*.npz'))) == 104
        if tag != 'C0':
            path = run / tag[0] / ('step' + tag[1:] + '.pt')
            assert digest(path) == path.with_suffix('.sha256').read_text().strip()
    out = run / 'analysis_src'
    out.mkdir(exist_ok=False)
    for file in ('r53_verify.py', 'r53_tables.py', 'r53_archive.py'):
        shutil.copyfile(HERE / file, out / file)
    command = [PYTHON, '-B', '-u', str(HERE / 'r53_verify.py'), str(run), 'all']
    with (run / 'verify.log').open('x') as stdout, (run / 'verify.err').open('x') as stderr:
        process = subprocess.Popen(command, env={**os.environ, **ENV, 'CUDA_VISIBLE_DEVICES': ''},
                                   stdin=subprocess.DEVNULL, stdout=stdout, stderr=stderr)
        code = process.wait()
        save(run / 'verification.json', dict(command=command, pid=process.pid, code=code, cuda=False))
    assert code == 0, (run / 'verify.err').read_text()[-1000:]
    paths = run / 'PATHS.txt'
    hashes = run / 'SHA256SUMS'
    files = sorted(path for path in run.rglob('*') if path.is_file())
    with paths.open('x') as index:
        for path in [run, HERE, CKPT, paths, hashes, *sorted(HERE.glob('*.py')), *files]:
            print(path, file=index)
    with hashes.open('x') as ledger:
        for path in [*files, paths]:
            print(digest(path), str(path.relative_to(run)), sep='  ', file=ledger)
    os.sync()
    for link in re.findall(r'\]\(([^)]+)\)', (run / 'R53_REPORT.md').read_text()):
        assert (run / link).is_file(), link
    print('PASS CPU verification, source locks, 520 images, 2080 image/rule rows, 24 contrasts, 5 fingerprints')
    print('SHA256SUMS', digest(hashes), len(files) + 1, 'files')


if __name__ == '__main__':
    main(Path(sys.argv[1]).resolve())