"""Transactional branch/build/validation control for the original public-data protocol."""
import contextlib
import hashlib
import json
import os
from pathlib import Path
import shutil
import sqlite3
import time
import uuid

from version_queue import atomic_json, manifest


class Forest:
    def __init__(self, root):
        self.root = Path(root)
        self.config = json.loads((self.root / 'config.json').read_text())
        self.branches = Path(self.config['branches_path'])
        self.db = sqlite3.connect(self.root / 'state.sqlite', timeout=120, isolation_level=None)
        self.db.row_factory = sqlite3.Row
        self.db.execute('PRAGMA synchronous=FULL')

    @classmethod
    def initialize(cls, root, config):
        root = Path(root)
        root.mkdir(parents=True)
        for name in ('snapshots', 'jobs'):
            (root / name).mkdir()
        Path(config['branches_path']).mkdir(parents=True)
        Path(config['control_socket']).parent.mkdir(parents=True, exist_ok=True)
        atomic_json(root / 'config.json', config)
        obj = cls(root)
        obj.db.executescript('''
          CREATE TABLE branches(id TEXT PRIMARY KEY, code_parent TEXT, selected_parent TEXT, created REAL);
          CREATE TABLE snapshots(id TEXT PRIMARY KEY, branch TEXT, digest TEXT, created REAL);
          CREATE TABLE jobs(id TEXT PRIMARY KEY, kind TEXT, branch TEXT, snapshot TEXT, state TEXT,
            created REAL, cpu INTEGER, ram_mb INTEGER, gpu_mb INTEGER, spec TEXT, result TEXT);
          CREATE TABLE settings(key TEXT PRIMARY KEY, value TEXT);
          CREATE TABLE events(time REAL, event TEXT, payload TEXT);
        ''')
        return obj

    @contextlib.contextmanager
    def transaction(self):
        self.db.execute('BEGIN IMMEDIATE')
        try:
            yield
            self.db.execute('COMMIT')
        except BaseException:
            self.db.execute('ROLLBACK')
            raise

    def event(self, event, payload):
        self.db.execute('INSERT INTO events VALUES (?,?,?)', (time.time(), event, json.dumps(payload)))

    def open(self):
        if time.time() >= self.config['development_deadline'] or self.db.execute("SELECT 1 FROM settings WHERE key='closed'").fetchone():
            raise ValueError('New work is closed')

    def fork(self, parent=None, selected_parent=None):
        with self.transaction():
            self.open()
            identity = 'v-' + uuid.uuid4().hex[:12]
            destination = self.branches / identity
            if parent:
                if not self.db.execute('SELECT 1 FROM snapshots WHERE id=?', (parent,)).fetchone():
                    raise ValueError('Unknown immutable parent snapshot')
                shutil.copytree(self.root / 'snapshots' / parent, destination)
                for path in [destination, *destination.rglob('*')]:
                    path.chmod(path.stat().st_mode | 0o200)
            else:
                destination.mkdir()
            self.db.execute('INSERT INTO branches VALUES (?,?,?,?)', (identity, parent, selected_parent or parent, time.time()))
            self.event('fork', {'branch': identity, 'code_parent': parent, 'selected_parent': selected_parent or parent})
            return {'branch': identity, 'workspace': str(destination)}

    def freeze(self, branch):
        self.open()
        if not self.db.execute('SELECT 1 FROM branches WHERE id=?', (branch,)).fetchone():
            raise ValueError('Unknown branch')
        if self.db.execute("SELECT 1 FROM jobs WHERE branch=? AND kind='build' AND state IN ('queued','running')", (branch,)).fetchone():
            raise ValueError('Wait for this branch build to finish before freezing')
        source = self.branches / branch
        before = manifest(source)
        if 'submission/start.sh' not in before:
            raise ValueError('submission/start.sh is required')
        if sum(row['bytes'] for row in before.values()) > 200_000_000_000:
            raise ValueError('Official workspace size limit exceeded')
        identity = 's-' + uuid.uuid4().hex[:12]
        target = self.root / 'snapshots' / identity
        shutil.copytree(source, target)
        if before != manifest(target) or before != manifest(source):
            raise ValueError('Branch changed during freeze; stop writers before freezing')
        digest = hashlib.sha256(json.dumps(before, sort_keys=True).encode()).hexdigest()
        for path in [target, *target.rglob('*')]:
            path.chmod(path.stat().st_mode & ~0o222)
        atomic_json(self.root / 'snapshots' / (identity + '.manifest.json'), before)
        self.db.execute('INSERT INTO snapshots VALUES (?,?,?,?)', (identity, branch, digest, time.time()))
        self.event('freeze', {'snapshot': identity, 'branch': branch, 'digest': digest})
        return identity

    def choose(self, snapshot):
        with self.transaction():
            self.open()
            if not self.db.execute('SELECT 1 FROM snapshots WHERE id=?', (snapshot,)).fetchone():
                raise ValueError('Choose an existing frozen snapshot')
            self.db.execute("INSERT OR REPLACE INTO settings VALUES ('selected',?)", (snapshot,))
            self.event('agent_selected', {'snapshot': snapshot})
        return {'selected': snapshot, 'selection': 'agent_explicit'}

    def enqueue(self, kind, branch, cpu, ram_mb, gpu_mb, command=None, questions=None, maximum=0):
        with self.transaction():
            self.open()
            if kind not in ('build', 'validate'):
                raise ValueError('Unknown work kind')
            for key, value in (('cpu', cpu), ('ram_mb', ram_mb), ('gpu_mb', gpu_mb)):
                if value < (0 if key == 'gpu_mb' else 1) or value > self.config['validation_' + key + '_budget']:
                    raise ValueError('Resource request exceeds allocation ' + key + ' budget')
            if not self.db.execute('SELECT 1 FROM branches WHERE id=?', (branch,)).fetchone():
                raise ValueError('Unknown branch')
            identity = 'j-' + uuid.uuid4().hex[:12]
            folder = self.root / 'jobs' / identity
            folder.mkdir()
            snapshot = None
            spec = {}
            if kind == 'build':
                if not command or len(command) > 20000:
                    raise ValueError('Build requires a bounded shell command')
                if self.db.execute("SELECT 1 FROM jobs WHERE branch=? AND kind='build' AND state IN ('queued','running')", (branch,)).fetchone():
                    raise ValueError('This branch already has an active build')
                spec['command'] = command
            else:
                if questions is not None or maximum:
                    raise ValueError('Sealed test uses the complete fixed test set')
                source = Path(self.config['test_path'])
                raw = source.read_bytes()
                if hashlib.sha256(raw).hexdigest() != self.config['test_sha256']:
                    raise RuntimeError('Sealed test integrity check failed')
                snapshot = self.freeze(branch)
                spec = {'questions': str(source), 'count': self.config['test_count'],
                        'questions_sha256': self.config['test_sha256']}
            self.db.execute('INSERT INTO jobs VALUES (?,?,?,?,?,?,?,?,?,?,NULL)',
                (identity, kind, branch, snapshot, 'queued', time.time(), cpu, ram_mb, gpu_mb, json.dumps(spec)))
            self.event('accepted', {'job': identity, 'kind': kind, 'branch': branch, 'snapshot': snapshot, **spec})
            return {'job': identity, 'snapshot': snapshot, 'state': 'queued'}

    def close(self, reason):
        with self.transaction():
            self.db.execute("INSERT OR IGNORE INTO settings VALUES ('closed',?)", (reason,))
            self.event('admission_closed', {'reason': reason})

    def jobs(self):
        return [dict(row) for row in self.db.execute('SELECT * FROM jobs ORDER BY created,id')]

    def selection(self):
        from test_contract import best_test_job
        jobs = self.jobs()
        if self.config.get('response_mode') == 'evidence':
            from sealed_checks import legacy_candidates
            jobs = legacy_candidates(self, jobs)
        job = best_test_job(jobs, self.config['test_count'], self.config['test_sha256'])
        snapshot = job['snapshot']
        expected = json.loads((self.root / 'snapshots' / (snapshot + '.manifest.json')).read_text())
        if manifest(self.root / 'snapshots' / snapshot) != expected:
            raise RuntimeError('Selected immutable snapshot changed')
        return snapshot
