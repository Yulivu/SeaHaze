#!/usr/bin/env python3
"""Detached deadline guard for an explicitly supplied set of project processes.

The push credential is read once from stdin and kept only in memory.  No process
outside the registered sessions is signalled.  All paths and the deadline are
provided by the caller, so the script is portable across research hosts.
"""

from __future__ import annotations

import argparse
import base64
import datetime as dt
import json
import os
import re
import signal
import subprocess
import tarfile
import time
from pathlib import Path

SECRET = re.compile(rb"(?:-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----|github_pat_[A-Za-z0-9_]{30,}|gh[pousr]_[A-Za-z0-9]{30,}|hf_[A-Za-z0-9]{32,}|sk-(?:proj-)?[A-Za-z0-9_-]{32,}|AKIA[0-9A-Z]{16}|[\"']?(?:api[_-]?key|access[_-]?token|password|passwd|client[_-]?secret)[\"']?\s*[:=]\s*[\"'][^\"'\r\n]{12,}[\"'])", re.I)


def process_start(pid):
    try:
        stat = (Path('/proc') / str(pid) / 'stat').read_text()
        return int(stat[stat.rfind(')') + 2:].split()[19])
    except (OSError, ValueError, IndexError):
        return None


def eligible_process(entry):
    pid = entry.get('pid')
    if not isinstance(pid, int) or pid <= 1 or process_start(pid) != entry.get('start'):
        return False
    try:
        cmd = (Path('/proc') / str(pid) / 'cmdline').read_bytes().split(b'\0')
        return os.fsencode(entry['module']) in cmd and os.getpgid(pid) == pid
    except (OSError, KeyError):
        return False


def stop_registered(registry):
    entries = []
    if registry.exists():
        for line in registry.read_text().splitlines():
            try:
                entry = json.loads(line)
                if eligible_process(entry):
                    os.killpg(entry['pid'], signal.SIGTERM)
                    entries.append(entry)
            except (OSError, ValueError, KeyError):
                continue
    until = time.monotonic() + 45
    while entries and time.monotonic() < until:
        entries = [x for x in entries if eligible_process(x)]
        if entries:
            time.sleep(1)
    for entry in entries:
        if eligible_process(entry):
            try:
                os.killpg(entry['pid'], signal.SIGKILL)
            except ProcessLookupError:
                pass
    return len(entries)


def parse_gpu(text):
    rows = {}
    for line in text.splitlines():
        index, free, total, util = (x.strip() for x in line.split(','))
        rows[int(index)] = {'free': int(free), 'total': int(total), 'util': int(util)}
    if set(rows) != {0, 1}:
        raise ValueError('expected two GPUs')
    return rows


def sample():
    command = ['nvidia-smi', '--query-gpu=index,memory.free,memory.total,utilization.gpu',
               '--format=csv,noheader,nounits']
    out = subprocess.check_output(command, text=True, timeout=12)
    return parse_gpu(out)


def usage_summary(rows):
    result = {}
    for gpu in ('0', '1'):
        points = [(x['utc'], x.get('gpu', {}).get(gpu, {}).get('util')) for x in rows]
        values = [v for _, v in points if isinstance(v, int)]
        intervals, start, last = [], None, None
        for stamp, value in points:
            moment = dt.datetime.fromisoformat(stamp)
            if value == 0:
                if start is None or (last is not None and (moment - last).total_seconds() > 90):
                    if start is not None and last is not None and (last - start).total_seconds() > 300:
                        intervals.append((start.isoformat(), last.isoformat()))
                    start = moment
                last = moment
            else:
                if start is not None and last is not None and (last - start).total_seconds() > 300:
                    intervals.append((start.isoformat(), last.isoformat()))
                start = last = None
        if start is not None and last is not None and (last - start).total_seconds() > 300:
            intervals.append((start.isoformat(), last.isoformat()))
        result[gpu] = {'mean': sum(values) / len(values) if values else None,
                       'samples': len(values), 'idle_intervals': intervals}
    return result


def sensitive(path):
    name = path.name.lower()
    if (name in {'.env', '.netrc', 'credentials', 'credentials.json', 'token', 'token.json', 'id_rsa', 'id_ed25519'}
            or (name.startswith('.env.') and name not in {'.env.example', '.env.sample'})
            or path.suffix.lower() in {'.pem', '.key', '.p12', '.pfx', '.pt', '.pth', '.safetensors', '.gguf'}):
        return True
    try:
        with path.open('rb') as handle:
            tail = b''
            while block := handle.read(1024 * 1024):
                data = tail + block
                if SECRET.search(data):
                    return True
                tail = data[-256:]
    except OSError:
        return True
    return False


def git_env(token):
    env = {k: v for k, v in os.environ.items() if not k.startswith('GIT_') and not k.lower().endswith('_proxy')}
    env.update({'GIT_TERMINAL_PROMPT': '0', 'GIT_CONFIG_NOSYSTEM': '1', 'GIT_CONFIG_GLOBAL': '/dev/null',
                'GIT_CONFIG_COUNT': '1', 'GIT_CONFIG_KEY_0': 'http.https://github.com/.extraheader',
                'GIT_CONFIG_VALUE_0': 'Authorization: Basic ' + base64.b64encode(('x-access-token:' + token).encode()).decode(),
                'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1'})
    return env


def git(repo, token, args, timeout=600):
    command = ['git', '-c', 'pack.threads=1', '-c', 'core.compression=1', '-c', 'gc.auto=0', *args]
    try:
        return subprocess.run(command, cwd=repo, env=git_env(token), stdout=subprocess.PIPE,
                              stderr=subprocess.DEVNULL, timeout=timeout, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return None


def ok(result):
    return result is not None and result.returncode == 0


def init_repo(root, token, url, branch):
    repo = root / '_git_private'
    repo.mkdir(mode=0o700, exist_ok=False)
    for cmd in (['init', '-q'], ['config', 'user.name', 'SeaHaze Migration'],
                ['config', 'user.email', 'migration@invalid.local'], ['remote', 'add', 'origin', url],
                ['config', 'remote.origin.promisor', 'true'], ['config', 'remote.origin.partialclonefilter', 'blob:none'],
                ['fetch', '--no-tags', '--depth=1', '--filter=blob:none', 'origin', f'{branch}:refs/remotes/origin/reclaim-base']):
        if not ok(git(repo, token, cmd)):
            return None
    for cmd in (['symbolic-ref', 'HEAD', 'refs/heads/reclaim-append'],
                ['update-ref', 'HEAD', 'refs/remotes/origin/reclaim-base'], ['read-tree', 'HEAD']):
        if not ok(git(repo, token, cmd)):
            return None
    return repo


def walk_source(path, root):
    if path.is_file() and not path.is_symlink():
        yield path
    elif path.is_dir() and not path.is_symlink():
        for directory, dirs, files in os.walk(path, followlinks=False):
            dirs[:] = [x for x in dirs if x not in {'.git', '_git_private', '_packages_private', '__pycache__'}
                       and not (Path(directory) / x).is_symlink()]
            for name in files:
                item = Path(directory) / name
                if not item.is_symlink() and item.is_file():
                    yield item


def publish(repo, token, branch, root, paths, label):
    if repo is None:
        return False, 'Git 初始化或认证失败'
    package_dir = root / '_packages_private'
    package_dir.mkdir(mode=0o700, exist_ok=True)
    archive = package_dir / f'{label}.tar.gz'
    count = skipped = 0
    with tarfile.open(archive, 'x:gz', compresslevel=1) as tar:
        for source in paths:
            source = Path(source)
            if not source.exists():
                skipped += 1
                continue
            for path in walk_source(source, root):
                if sensitive(path):
                    skipped += 1
                    continue
                before = path.stat()
                tar.add(path, arcname=str(path).lstrip('/'), recursive=False)
                after = path.stat()
                if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
                    return False, '源文件在打包时变化'
                count += 1
    parts = []
    with archive.open('rb') as stream:
        while chunk := stream.read(80000000):
            name = f'{label}.tar.gz.part{len(parts):04d}'
            with (repo / name).open('xb') as out:
                out.write(chunk)
            parts.append(name)
    for name in parts:
        if not ok(git(repo, token, ['add', '--', name])) or not ok(git(repo, token, ['commit', '-q', '-m', f'reclaim {label} {name}'])):
            return False, '本地提交失败'
        if not ok(git(repo, token, ['push', 'origin', f'HEAD:{branch}'], timeout=1800)):
            return False, '增量推送失败'
    head = git(repo, token, ['rev-parse', 'HEAD'])
    remote = git(repo, token, ['ls-remote', 'origin', branch], timeout=120)
    same = ok(head) and ok(remote) and remote.stdout.split(b'\t')[0] == head.stdout.strip()
    return bool(same and not skipped), f'{count} 文件，{len(parts)} 块，跳过 {skipped}，远端头{"一致" if same else "未核对"}'


def report_text(rows, state, continuation):
    stats = usage_summary(rows)
    lines = ['# MIGRATION_FINAL', '', '## 有效最终件与作废历史件',
             '- 有效：dev3 题目及金标、筛后最终表、v4 冻结标签；core3 / demo 仅以新生成并通过检查的部分为有效。',
             '- 作废：旧 ReSet dev / demo / core（占位符污染）；保留历史但不作为有效证据。',
             f'- 增量推送与远端核对：{state}', '', '## 新机器下载',
             '- 优先：Qwen 27B（生成、定位及判官）；Gemma 31B（第二判官）。',
             '- Mistral Small 24B：第二底模泛化实验；其他模型按各历史实验记录下载。',
             '- 原始数据：Hugging Face `PygmalionAI/PIPPA` 的 `pippa_deduped.jsonl`；可能需要先接受条款。',
             '', '## 未完成任务与续跑命令']
    lines.extend(f'- {x}' for x in continuation)
    lines += ['', '## GPU 利用率与空闲超过五分钟']
    for gpu, value in stats.items():
        mean = '未知' if value['mean'] is None else f'{value["mean"]:.1f}%'
        lines.append(f'- GPU{gpu}：平均 {mean}，有效样本 {value["samples"]}；空闲区间（UTC）：{value["idle_intervals"] or "无已观测区间"}。')
    return '\n'.join(lines) + '\n'


def run(config, token):
    root = Path(config['root']); deadline = dt.datetime.fromisoformat(config['deadline'])
    if deadline.tzinfo is None:
        raise ValueError('deadline needs timezone')
    os.umask(0o077)
    root.mkdir(mode=0o700, parents=True, exist_ok=False)
    registry = root / 'registered_processes.jsonl'
    with registry.open('x', encoding='utf8') as handle:
        for entry in config.get('initial_processes', []):
            if eligible_process(entry):
                handle.write(json.dumps(entry) + '\n')
    # A separate process enforces the deadline even if Git or packaging blocks.
    deadline_pid = os.fork()
    if deadline_pid == 0:
        while True:
            remaining = (deadline - dt.datetime.now(dt.timezone.utc)).total_seconds()
            if remaining <= 0:
                break
            time.sleep(min(remaining, 30))
        survivors = stop_registered(registry)
        (root / 'deadline_stop.json').write_text(json.dumps({'survivors': survivors}))
        os._exit(0)
    (root / 'deadline_guard.json').write_text(json.dumps({'pid': deadline_pid, 'deadline': deadline.isoformat()}))
    sample_file = root / 'gpu_samples.jsonl'
    sampler_pid = os.fork()
    if sampler_pid == 0:
        while dt.datetime.now(dt.timezone.utc) < deadline:
            started = time.monotonic()
            stamp = dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds')
            try:
                gpu = {str(k): v for k, v in sample().items()}
            except (OSError, ValueError, subprocess.SubprocessError):
                gpu = {}
            try:
                with sample_file.open('a', encoding='utf8') as handle:
                    handle.write(json.dumps({'utc': stamp, 'gpu': gpu}) + '\n'); handle.flush()
            except OSError:
                pass
            time.sleep(max(0.0, min(60 - (time.monotonic() - started),
                                    (deadline - dt.datetime.now(dt.timezone.utc)).total_seconds())))
        os._exit(0)
    (root / 'sampler_guard.json').write_text(json.dumps({'pid': sampler_pid}))
    repo = init_repo(root, token, config['url'], config['branch'])
    requests_done = set()
    while dt.datetime.now(dt.timezone.utc) < deadline:
        for request in sorted(root.glob('publish_request_*.json')):
            if request.name in requests_done:
                continue
            try:
                data = json.loads(request.read_bytes())
                paths = [Path(x).resolve() for x in data['paths']]
                if any(root.resolve() not in p.parents and p != root.resolve() for p in paths):
                    raise ValueError('publish scope')
                published, detail = publish(repo, token, config['branch'], root, paths, request.stem)
                (root / (request.stem + '.result.json')).write_text(json.dumps({'ok': published, 'detail': detail}))
                requests_done.add(request.name)
            except (OSError, ValueError, KeyError, tarfile.TarError):
                requests_done.add(request.name)
        time.sleep(min(1.0, max(0.0, (deadline-dt.datetime.now(dt.timezone.utc)).total_seconds())))
    # The independent guard may already be stopping them; repeating SIGTERM is safe.
    survivors = stop_registered(registry)
    os.waitpid(sampler_pid, 0)
    rows = [json.loads(line) for line in sample_file.read_text().splitlines()] if sample_file.exists() else []
    sources = [Path(x) for x in config['final_paths']] + [root]
    try:
        success, detail = publish(repo, token, config['branch'], root, sources, 'reclaim_final_data')
    except (OSError, ValueError, tarfile.TarError):
        success, detail = False, '打包或推送异常'
    continuation_path = root / 'continuation.txt'
    continuation = continuation_path.read_text().splitlines() if continuation_path.exists() else ['任务实现或续跑命令尚未提供。']
    status = ('成功' if success else '未完全成功') + f'（{detail}；未确认退出的任务 {survivors}）'
    final = root / 'MIGRATION_FINAL.md'
    final.write_text(report_text(rows, status, continuation), encoding='utf8')
    try:
        publish(repo, token, config['branch'], root, [final], 'reclaim_final_report')
    except (OSError, ValueError, tarfile.TarError):
        pass


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--daemon', action='store_true')
    args = parser.parse_args()
    config = json.loads(input()); token = config.pop('token')
    if args.daemon:
        pid = os.fork()
        if pid:
            print(json.dumps({'pid': pid}), flush=True)
            return
        os.setsid()
        null = os.open(os.devnull, os.O_RDWR)
        for fd in (0, 1, 2):
            os.dup2(null, fd)
        if null > 2:
            os.close(null)
    run(config, token)


if __name__ == '__main__':
    main()
