"""Host-local, cross-campaign leases for complete AutoRAG service port blocks."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import time


def process_start(pid):
    return Path(f'/proc/{pid}/stat').read_text().split()[21]


def lease_directory():
    directory = Path('/tmp') / f'autorag-port-leases-{os.getuid()}'
    directory.mkdir(mode=0o700, exist_ok=True)
    if directory.stat().st_uid != os.getuid():
        raise RuntimeError('Port lease directory owner mismatch')
    return directory


def inherited_base():
    filename = os.environ.get('RAGENG_PORT_LEASE_FILE')
    if not filename:
        return None
    path = Path(filename)
    if path.parent != lease_directory():
        raise RuntimeError('Unrecognized port lease directory')
    record = json.loads(path.read_text())
    if process_start(record['pid']) != record['start_ticks']:
        raise RuntimeError('Port lease owner exited or changed')
    with path.open('r+') as check:
        try:
            fcntl.flock(check, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            pass
        else:
            fcntl.flock(check, fcntl.LOCK_UN)
            raise RuntimeError('Port lease is not held')
    if str(record['base']) != os.environ.get('RAGENG_PORT_BASE'):
        raise RuntimeError('Port lease base mismatch')
    return record['base']


class PortLease:
    def __init__(self, preferred=None):
        self.preferred = preferred
        self.file = None
        self.base = None

    def acquire(self):
        low, high = map(int, Path('/proc/sys/net/ipv4/ip_local_port_range').read_text().split())
        bases = list(range(10000, 30000, 100))
        if self.preferred in bases:
            bases.remove(self.preferred)
            bases.insert(0, self.preferred)
        for base in bases:
            if not (base + 59 < low or base > high):
                continue
            handle = (lease_directory() / f'{base}.lock').open('a+')
            sockets = []
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                for port in range(base, base + 60):
                    probe = socket.socket()
                    sockets.append(probe)
                    probe.bind(('127.0.0.1', port))
            except (BlockingIOError, OSError):
                handle.close()
                continue
            finally:
                for probe in sockets:
                    probe.close()
            self.file = handle
            self.base = base
            record = {'base': base, 'pid': os.getpid(), 'start_ticks': process_start(os.getpid()),
                      'host': socket.gethostname(), 'created': time.time()}
            handle.seek(0)
            handle.truncate()
            json.dump(record, handle)
            handle.flush()
            return self
        raise RuntimeError('No free leased service port block')

    def environment(self):
        return {'RAGENG_PORT_BASE': str(self.base), 'RAGENG_PORT_JOB': os.environ.get('SLURM_JOB_ID', ''),
                'RAGENG_PORT_LEASE_FILE': self.file.name}

    def close(self):
        if self.file is not None:
            self.file.close()
            self.file = None

    def __enter__(self):
        return self.acquire()

    def __exit__(self, *args):
        self.close()


def run(command, preferred=None):
    with PortLease(preferred) as lease:
        env = {**os.environ, **lease.environment()}
        print(json.dumps({'event': 'PORT_LEASE', 'base': lease.base, 'owner': os.getpid()}), flush=True)
        child = subprocess.Popen(command, env=env, start_new_session=True)

        def forward(signum, frame):
            if child.poll() is None:
                os.killpg(child.pid, signum)

        signal.signal(signal.SIGTERM, forward)
        signal.signal(signal.SIGINT, forward)
        try:
            return child.wait()
        finally:
            # All managed services inherit this session, and may outlive their shell.
            try:
                os.killpg(child.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            time.sleep(2)
            try:
                os.killpg(child.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--preferred', type=int)
    parser.add_argument('command', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command
    if command and command[0] == '--':
        command = command[1:]
    if not command:
        parser.error('A command is required')
    raise SystemExit(run(command, args.preferred))
