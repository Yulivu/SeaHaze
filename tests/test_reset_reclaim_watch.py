import json
import subprocess
from pathlib import Path

from scripts.reset_reclaim_watch import eligible_process, init_repo, parse_gpu, process_start, publish, usage_summary


def test_process_identity_fails_closed():
    import os

    assert process_start(os.getpid()) is None or isinstance(process_start(os.getpid()), int)
    assert not eligible_process({'pid': 999999999, 'start': 0, 'module': 'irrelevant'})


def test_gpu_samples_and_idle_intervals():
    assert parse_gpu('0, 80, 100, 70\n1, 77, 100, 30\n')[1]['free'] == 77
    rows = [{'utc': f'2026-12-12T00:0{i}:00+00:00', 'gpu': {'0': {'util': 0}, '1': {'util': 100}}}
            for i in range(7)]
    result = usage_summary(rows)
    assert result['0']['mean'] == 0 and len(result['0']['idle_intervals']) == 1
    assert result['1']['mean'] == 100 and not result['1']['idle_intervals']


def test_append_fast_forward_without_overwriting_remote(tmp_path):
    bare = tmp_path / 'remote.git'
    seed = tmp_path / 'seed'
    subprocess.run(['git', 'init', '--bare', '-q', str(bare)], check=True)
    seed.mkdir()
    for cmd in (['init', '-q'], ['config', 'user.name', 'Test'], ['config', 'user.email', 'test@example.invalid']):
        subprocess.run(['git', *cmd], cwd=seed, check=True)
    (seed / 'old.txt').write_text('preserve')
    subprocess.run(['git', 'add', 'old.txt'], cwd=seed, check=True)
    subprocess.run(['git', 'commit', '-q', '-m', 'old'], cwd=seed, check=True)
    subprocess.run(['git', 'push', '-q', str(bare), 'HEAD:refs/heads/migrate/data'], cwd=seed, check=True)
    root = tmp_path / 'run'; root.mkdir()
    source = root / 'new.json'; source.write_text(json.dumps({'answer': 1}))
    repo = init_repo(root, '', bare.as_uri(), 'refs/heads/migrate/data')
    assert repo is not None
    success, detail = publish(repo, '', 'refs/heads/migrate/data', root, [source], 'test_data')
    assert success, detail
    old = subprocess.check_output(['git', '--git-dir', str(bare), 'show', 'refs/heads/migrate/data:old.txt'])
    assert old == b'preserve'
    names = subprocess.check_output(['git', '--git-dir', str(bare), 'ls-tree', '--name-only', 'refs/heads/migrate/data'], text=True)
    assert 'test_data.tar.gz.part0000' in names


def test_secret_is_never_archived(tmp_path):
    from scripts.reset_reclaim_watch import sensitive

    path = tmp_path / 'data.txt'; path.write_text('password="' + 'x' * 24 + '"')
    assert sensitive(path)
