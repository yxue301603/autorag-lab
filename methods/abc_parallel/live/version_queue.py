"""Persistent asynchronous validation queue. Linux runtime, stdlib-only control plane."""
import argparse
import contextlib
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import signal
import sqlite3
import subprocess
import sys
import time
import uuid


def atomic_json(path, value):
    path = Path(path)
    temp = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    os.replace(temp, path)


class SnapshotSymlinkError(ValueError):
    """Safe public error code. A snapshot cannot depend on a link target."""


def manifest(root):
    result = {}
    for path in sorted(Path(root).rglob('*')):
        if path.is_symlink():
            raise SnapshotSymlinkError('Snapshots must contain regular files, not symlinks: ' + str(path))
        if path.is_file():
            digest = hashlib.sha256()
            with path.open('rb') as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b''):
                    digest.update(chunk)
            result[path.relative_to(root).as_posix()] = {'sha256': digest.hexdigest(), 'bytes': path.stat().st_size}
    return result


class Queue:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.config = json.loads((self.root / 'config.json').read_text(encoding='utf-8'))
        self.branches = Path(self.config.get('branches_path', self.root / 'branches'))
        self.db = sqlite3.connect(self.root / 'queue.sqlite', timeout=120, isolation_level=None)
        self.db.row_factory = sqlite3.Row
        # Rollback journals avoid WAL shared-memory semantics on the campaign's shared filesystem.
        self.db.execute('PRAGMA journal_mode=DELETE')
        self.db.execute('PRAGMA synchronous=FULL')

    @contextlib.contextmanager
    def transaction(self):
        self.db.execute('BEGIN IMMEDIATE')
        try:
            yield
            self.db.execute('COMMIT')
        except BaseException:
            self.db.execute('ROLLBACK')
            raise

    @classmethod
    def initialize(cls, root, config):
        root = Path(root)
        root.mkdir(parents=True, exist_ok=False)
        for name in ('branches', 'snapshots', 'attempts'):
            (root / name).mkdir()
        atomic_json(root / 'config.json', config)
        if 'branches_path' in config:
            Path(config['branches_path']).mkdir(parents=True, exist_ok=False)
        if 'control_socket' in config:
            Path(config['control_socket']).parent.mkdir(parents=True, exist_ok=True)
        q = cls(root)
        q.db.executescript('''
            CREATE TABLE versions (
                id TEXT PRIMARY KEY, parent TEXT, created REAL NOT NULL,
                snapshot TEXT, digest TEXT UNIQUE, submitted REAL, state TEXT NOT NULL,
                attempt INTEGER NOT NULL DEFAULT 0, score REAL, detail TEXT,
                cpu INTEGER, ram_mb INTEGER, gpu_mb INTEGER);
            CREATE TABLE events (time REAL NOT NULL, version TEXT, event TEXT NOT NULL, detail TEXT);
        ''')
        return q

    def event(self, version, event, detail=None):
        self.db.execute('INSERT INTO events VALUES (?,?,?,?)', (time.time(), version, event, json.dumps(detail)))

    def fork(self, parent=None):
        if time.time() >= self.config['development_deadline']:
            raise ValueError('Development deadline passed')
        identity = 'v-' + uuid.uuid4().hex[:12]
        target = self.branches / identity
        with self.transaction():
            if parent:
                row = self.db.execute('SELECT * FROM versions WHERE id=?', (parent,)).fetchone()
                if not row or not row['snapshot']:
                    raise ValueError('Parent must have an immutable submitted snapshot')
                shutil.copytree(self.root / row['snapshot'], target)
                for path in target.rglob('*'):
                    path.chmod(path.stat().st_mode | 0o200)
                target.chmod(target.stat().st_mode | 0o200)
            else:
                target.mkdir()
            self.db.execute('INSERT INTO versions (id,parent,created,state) VALUES (?,?,?,?)',
                            (identity, parent, time.time(), 'developing'))
            self.event(identity, 'fork', {'parent': parent})
        return {'version': identity, 'workspace': str(target)}

    def submit(self, identity, cpu, ram_mb, gpu_mb):
        if cpu < 1 or ram_mb < 1 or gpu_mb < 0:
            raise ValueError('Invalid resource request')
        for field, requested in (('cpu', cpu), ('ram_mb', ram_mb), ('gpu_mb', gpu_mb)):
            if requested > self.config['validation_' + field + '_budget']:
                raise ValueError('Requested ' + field + ' exceeds allocation validation budget')
        with self.transaction():
            if time.time() >= self.config['development_deadline']:
                raise ValueError('New validation admission closed at development deadline')
            row = self.db.execute('SELECT * FROM versions WHERE id=?', (identity,)).fetchone()
            if not row:
                raise ValueError('Unknown version')
            if row['state'] != 'developing':
                return dict(row)
            source = self.branches / identity
            before = manifest(source)
            if 'submission/start.sh' not in before:
                raise ValueError('submission/start.sh is required')
            if sum(f['bytes'] for f in before.values()) > self.config['workspace_limit_bytes']:
                raise ValueError('Workspace size limit exceeded')
            stage = self.root / 'snapshots' / (identity + '.staging-' + uuid.uuid4().hex)
            try:
                shutil.copytree(source, stage)
                copied = manifest(stage)
                if copied != before or manifest(source) != before:
                    raise ValueError('Workspace changed while freezing. Stop its writers and submit again')
                digest = hashlib.sha256(json.dumps(copied, sort_keys=True).encode()).hexdigest()
                duplicate = self.db.execute('SELECT id,state FROM versions WHERE digest=?', (digest,)).fetchone()
                if duplicate:
                    self.event(identity, 'duplicate', dict(duplicate))
                    return {'duplicate_of': duplicate['id'], 'state': duplicate['state']}
                if time.time() >= self.config['development_deadline']:
                    raise ValueError('Freeze completed after development deadline')
                target = self.root / 'snapshots' / identity
                if target.exists():
                    if manifest(target) == copied:
                        shutil.rmtree(stage)
                    else:
                        target.rename(target.with_name(target.name + '.orphan-' + uuid.uuid4().hex))
                        os.replace(stage, target)
                else:
                    os.replace(stage, target)
                for path in target.rglob('*'):
                    path.chmod(path.stat().st_mode & ~0o222)
                target.chmod(target.stat().st_mode & ~0o222)
                atomic_json(self.root / 'snapshots' / (identity + '.manifest.json'), copied)
                self.db.execute('UPDATE versions SET snapshot=?,digest=?,submitted=?,state=?,cpu=?,ram_mb=?,gpu_mb=? WHERE id=?',
                                (str(target.relative_to(self.root)), digest, time.time(), 'queued', cpu, ram_mb, gpu_mb, identity))
                self.event(identity, 'submitted', {'digest': digest})
            finally:
                if stage.exists():
                    shutil.rmtree(stage)
        return self.status(identity)

    def status(self, identity=None):
        if identity:
            row = self.db.execute('SELECT * FROM versions WHERE id=?', (identity,)).fetchone()
            return dict(row) if row else None
        return [dict(row) for row in self.db.execute('SELECT * FROM versions ORDER BY created,id')]

    def finish(self, row, result):
        expected = json.loads((self.root / 'snapshots' / (row['id'] + '.manifest.json')).read_text())
        if manifest(self.root / row['snapshot']) != expected:
            result = {'state': 'tampered', 'reason': 'Snapshot changed during validation'}
        state = result['state']
        if state == 'infrastructure_failure':
            state = 'retryable'
        score = result.get('score')
        if state == 'valid' and (score is None or not math.isfinite(score)):
            raise ValueError('Valid score must be finite')
        with self.transaction():
            self.db.execute('UPDATE versions SET state=?,score=?,detail=? WHERE id=? AND state=?',
                            (state, score, json.dumps(result), row['id'], 'running'))
            self.event(row['id'], state, result)

    def retry(self, identity):
        with self.transaction():
            row = self.status(identity)
            if row['state'] != 'retryable':
                raise ValueError('Only verified infrastructure failures can be retried')
            if time.time() >= self.config['drain_deadline']:
                raise ValueError('Allocation drain deadline passed')
            self.db.execute('UPDATE versions SET state=? WHERE id=?', ('queued', identity))
            self.event(identity, 'retry_authorized')

    def select(self):
        if time.time() < self.config['development_deadline']:
            raise ValueError('Development is still open')
        if self.db.execute("SELECT count(*) FROM versions WHERE state IN ('queued','running','retryable')").fetchone()[0]:
            raise ValueError('Validation queue has unfinished or retryable work')
        row = self.db.execute("SELECT * FROM versions WHERE state='valid' ORDER BY score DESC,submitted,id LIMIT 1").fetchone()
        if not row:
            raise ValueError('No valid complete-dev validation')
        expected = json.loads((self.root / 'snapshots' / (row['id'] + '.manifest.json')).read_text())
        if manifest(self.root / row['snapshot']) != expected:
            raise ValueError('Selected snapshot integrity failure')
        result = dict(row)
        result['dev_sha256'] = self.config['dev_sha256']
        result['model_identity'] = self.config['model_identity']
        atomic_json(self.root / 'selected.json', result)
        return result


def available_resources(config):
    """Measured host headroom, capped by this allocation's explicit budget."""
    memory = dict(line.split(':', 1) for line in Path('/proc/meminfo').read_text().splitlines())
    ram = int(memory['MemAvailable'].strip().split()[0]) // 1024
    output = subprocess.check_output(['nvidia-smi', '--query-gpu=memory.free', '--format=csv,noheader,nounits',
                                      '--id=' + config['gpu_uuid']], text=True)
    gpu = int(output.strip())
    # Keep physical availability separate from the booking cap checked in fits().
    return {'cpu': config['validation_cpu_budget'], 'ram_mb': ram, 'gpu_mb': gpu}


def fits(row, active, config, measured):
    # Concurrency follows available resources rather than a fixed job count.
    for field, reserve in (('cpu', 0), ('ram_mb', config['ram_headroom_mb']), ('gpu_mb', config['gpu_headroom_mb'])):
        booked = sum(job[field] for job in active)
        budget = config['validation_' + field + '_budget']
        if booked + row[field] > budget or (row[field] and row[field] + reserve > measured[field]):
            return False
    return True


def process_alive(attempt):
    lease = attempt / 'lease.json'
    if not lease.exists():
        return False
    identity = json.loads(lease.read_text())
    try:
        stat = Path('/proc/' + str(identity['pid']) + '/stat').read_text().rsplit(')', 1)[1].split()
        return stat[0] != 'Z' and stat[19] == identity['start_ticks']
    except FileNotFoundError:
        return False


def serve(queue):
    import fcntl
    from preflight import check
    failures = check(queue.config, runtime=True)
    if failures:
        raise ValueError('; '.join(failures))
    lock = (queue.root / 'controller.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    from control_api import start
    control_server = start(queue.root)
    children = {}
    while True:
        rows = queue.status()
        for row in rows:
            if row['state'] != 'running':
                continue
            attempt = queue.root / 'attempts' / (row['id'] + '-' + str(row['attempt']))
            child = children.get(row['id'])
            if child:
                child.poll()
            if process_alive(attempt):
                continue
            if not (attempt / 'result.json').exists():
                # Startup transaction and child lease are allowed a bounded reconciliation window.
                if time.time() - attempt.stat().st_mtime < 30:
                    continue
                queue.finish(row, {'state': 'infrastructure_failure', 'reason': 'Attempt exited without result; inspect logs before retry'})
            else:
                queue.finish(row, json.loads((attempt / 'result.json').read_text()))
        if time.time() >= queue.config['drain_deadline']:
            with queue.transaction():
                queue.db.execute("UPDATE versions SET state='incomplete',detail=? WHERE state IN ('queued','retryable')",
                                 (json.dumps({'reason': 'allocation validation drain deadline reached', 'score': None}),))
            if not any(row['state'] == 'running' for row in queue.status()):
                return
        active = [row for row in queue.status() if row['state'] == 'running']
        measured = available_resources(queue.config)
        for row in queue.status():
            if row['state'] != 'queued' or not fits(row, active, queue.config, measured):
                continue
            with queue.transaction():
                attempt_no = row['attempt'] + 1
                attempt = queue.root / 'attempts' / (row['id'] + '-' + str(attempt_no))
                attempt.mkdir()
                occupied = set()
                for running in active:
                    resource_path = queue.root / 'attempts' / (running['id'] + '-' + str(running['attempt'])) / 'resources.json'
                    occupied.update(json.loads(resource_path.read_text())['cpu_ids'])
                available = [cpu for cpu in queue.config['validation_cpu_ids'] if cpu not in occupied]
                if len(available) < row['cpu']:
                    raise RuntimeError('CPU reservation mismatch')
                atomic_json(attempt / 'resources.json', {'cpu_ids': available[:row['cpu']]})
                queue.db.execute('UPDATE versions SET state=?,attempt=? WHERE id=? AND state=?',
                                 ('running', attempt_no, row['id'], 'queued'))
                queue.event(row['id'], 'started', {'attempt': attempt_no})
            log = (attempt / 'runner.log').open('w')
            child = subprocess.Popen([sys.executable, str(Path(__file__).with_name('official_validation.py')),
                                      str(queue.root), row['id'], str(attempt)], stdout=log, stderr=subprocess.STDOUT,
                                     start_new_session=True)
            log.close()
            children[row['id']] = child
            row['attempt'] = attempt_no
            active.append(row)
            for field in ('ram_mb', 'gpu_mb'):
                measured[field] -= row[field]
        atomic_json(queue.root / 'heartbeat.json', {'time': time.time(), 'active': [r['id'] for r in active]})
        if time.time() >= queue.config['development_deadline'] and not any(r['state'] in ('queued', 'running', 'retryable') for r in queue.status()):
            return
        time.sleep(2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', required=True)
    sub = parser.add_subparsers(dest='command', required=True)
    init = sub.add_parser('init'); init.add_argument('--config', required=True)
    fork = sub.add_parser('fork'); fork.add_argument('--parent')
    submit = sub.add_parser('submit'); submit.add_argument('version')
    submit.add_argument('--cpu', type=int, required=True)
    submit.add_argument('--ram-mb', type=int, required=True)
    submit.add_argument('--gpu-mb', type=int, required=True)
    retry = sub.add_parser('retry'); retry.add_argument('version')
    for name in ('status', 'serve', 'select'):
        sub.add_parser(name)
    args = parser.parse_args()
    if args.command == 'init':
        from preflight import check
        config = json.loads(Path(args.config).read_text())
        failures = check(config)
        if failures:
            raise ValueError('; '.join(failures))
        Queue.initialize(args.root, config)
        return
    queue = Queue(args.root)
    if args.command == 'fork':
        result = queue.fork(args.parent)
    elif args.command == 'submit':
        result = queue.submit(args.version, args.cpu, args.ram_mb, args.gpu_mb)
    elif args.command == 'retry':
        result = queue.retry(args.version)
    elif args.command == 'serve':
        result = serve(queue)
    elif args.command == 'select':
        result = queue.select()
    else:
        result = queue.status()
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
