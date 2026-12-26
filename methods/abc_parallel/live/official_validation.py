"""One complete-dev attempt using unchanged upstream evaluator, reader and scorer."""
import ctypes
import hashlib
import json
import os
from pathlib import Path
import signal
import shlex
import socket
import subprocess
import sys
import time
import tempfile
import shutil
import urllib.request

from version_queue import Queue, atomic_json, manifest


class InfrastructureFailure(RuntimeError):
    pass


class ResourceExceeded(RuntimeError):
    pass


def unused_port():
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        return sock.getsockname()[1]


def health(url):
    try:
        with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(url + '/health', timeout=2) as response:
            return response.status == 200
    except OSError:
        return False


class Attempt:
    def __init__(self, queue, version, output):
        import psutil
        self.psutil = psutil
        self.queue = queue
        self.config = queue.config
        self.row = queue.status(version)
        self.output = output
        self.root = Path(self.config['upstream_root'])
        self.process = psutil.Process()
        self.started = time.time()
        self.environment = dict(os.environ)
        self.environment.update(RAGENG_ROOT=str(self.root), CUDA_VISIBLE_DEVICES=self.config['gpu_uuid'])
        self.environment.pop('http_proxy', None)
        self.environment.pop('https_proxy', None)
        self.logs = []
        self.port_leases = []
        # Adopt orphaned evaluator/service descendants, even after setsid().
        if ctypes.CDLL(None).prctl(36, 1, 0, 0, 0) != 0:
            raise InfrastructureFailure('Could not enable child subreaper')

    def check_limits(self):
        if time.time() >= self.config['drain_deadline']:
            raise TimeoutError('Allocation validation drain deadline reached')
        children = self.process.children(recursive=True)
        if hasattr(self, 'service_port'):
            from port_guard import listener_pids
            listeners = listener_pids(self.service_port)
            if listeners - {child.pid for child in children}:
                raise InfrastructureFailure('Candidate listener belongs to another process tree')
        rss = 0
        for child in children:
            try:
                rss += child.memory_info().rss
            except self.psutil.NoSuchProcess:
                pass
        if rss > self.row['ram_mb'] * 1024 * 1024:
            raise ResourceExceeded('Validation process tree exceeded reserved RAM')
        gpu = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid,used_gpu_memory,gpu_uuid',
                                      '--format=csv,noheader,nounits'], text=True)
        pids = {child.pid for child in children}
        used = 0
        for line in gpu.splitlines():
            pid, mb, identity = [part.strip() for part in line.split(',')]
            if int(pid) in pids and identity == self.config['gpu_uuid']:
                used += int(mb)
        if used > self.row['gpu_mb']:
            raise ResourceExceeded('Validation process tree exceeded reserved GPU memory')

    def start(self, command, name, environment=None):
        stream = (self.output / (name + '.log')).open('w')
        self.logs.append(stream)
        return subprocess.Popen(command, cwd=self.root, env=environment or self.environment,
                                stdout=stream, stderr=subprocess.STDOUT)

    def run(self, command, name):
        proc = self.start(command, name)
        while proc.poll() is None:
            self.check_limits()
            time.sleep(0.5)
        if proc.returncode:
            raise RuntimeError(name + ' failed; inspect ' + str(self.output / (name + '.log')))

    def cleanup(self):
        # Only descendants of this attempt are signalled. No account-wide process matching.
        children = self.process.children(recursive=True)
        for proc in children:
            try:
                proc.terminate()
            except self.psutil.NoSuchProcess:
                pass
        _, alive = self.psutil.wait_procs(children, timeout=3)
        for proc in alive:
            try:
                proc.kill()
            except self.psutil.NoSuchProcess:
                pass
        self.psutil.wait_procs(alive, timeout=3)
        for stream in self.logs:
            stream.close()
        for lease in self.port_leases:
            lease.close()
        if hasattr(self, 'socket_dir'):
            shutil.rmtree(self.socket_dir)

    def audit_gateway(self):
        from multireader.gateway_audit import audit
        return audit(self.output)

    def evaluate(self):
        config = self.config
        questions = Path(config['dev_path'])
        if hashlib.sha256(questions.read_bytes()).hexdigest() != config['dev_sha256']:
            raise RuntimeError('Dev manifest changed')
        records = [json.loads(line) for line in questions.read_text().split('\n') if line.strip()]
        if len(records) != config['dev_count'] or len({r['qid'] for r in records}) != len(records):
            raise RuntimeError('Wrong dev count or duplicate qids')
        expected = json.loads((self.queue.root / 'snapshots' / (self.row['id'] + '.manifest.json')).read_text())
        workspace = self.queue.root / self.row['snapshot']
        if manifest(workspace) != expected:
            raise RuntimeError('Snapshot manifest changed before evaluation')
        if not health(config['build_gateway']):
            raise InfrastructureFailure('Shared baseline-compatible build gateway is unavailable')
        resources = json.loads((self.output / 'resources.json').read_text())
        os.sched_setaffinity(0, resources['cpu_ids'])
        from port_guard import reserve_port, require_owner
        service_port = 18000
        self.socket_dir = Path(tempfile.mkdtemp(prefix='abc-test-', dir='/tmp'))
        self.socket_dir.chmod(0o700)
        gateway_socket = str(self.socket_dir / 'gateway.sock')
        self.environment['GATEWAY_ADMIN_TOKEN'] = 'validation-' + os.urandom(24).hex()
        self.environment['SEALED_GATEWAY_UDS'] = gateway_socket
        gateway_environment = dict(self.environment)
        gateway = self.start([config['vllm_python'], str(self.root / 'gateway/gateway.py'),
                              '--mode', 'eval', '--uds', gateway_socket, '--upstream', config['build_gateway'],
                              '--log', str(self.output / 'gateway.jsonl'), '--calls', str(config['budget_calls']),
                              '--tokens', str(config['budget_tokens']), '--seconds', str(config['budget_seconds'])],
                             'gateway', gateway_environment)
        for _ in range(60):
            self.check_limits()
            if gateway.poll() is not None:
                raise InfrastructureFailure('Attempt gateway exited during startup')
            if Path(gateway_socket).exists():
                break
            time.sleep(0.5)
        else:
            raise InfrastructureFailure('Attempt gateway readiness timeout')
        prediction = self.output / 'predictions.jsonl'
        service_command = shlex.join(['bash', str(self.root / 'scripts/run_service.sh'), str(workspace),
                                      config['corpus_dir'], str(self.output / 'scratch'), str(service_port),
                                      'none', str(self.socket_dir)])
        self.run([config['vllm_python'], str(self.root / 'evaluator.py'),
                  '--response-mode', config['response_mode'], '--workspace', str(workspace),
                  '--questions', str(questions), '--out', str(prediction), '--gateway-uds', gateway_socket,
                  '--service-uds', str(self.socket_dir / 'service.sock'), '--corpus-dir', config['corpus_dir'],
                  '--scratch-dir', str(self.output / 'scratch'), '--service-log', str(self.output / 'service.log'),
                  '--port', str(service_port), '--answer-timeout', str(config['budget_seconds']),
                  '--service-cmd', service_command], 'evaluator')
        if config['response_mode'] == 'evidence':
            evidence = self.output / 'evidence.jsonl'
            prediction.rename(evidence)
            self.run([config['base_python'], str(Path(__file__).with_name('sealed_checks.py')),
                      str(self.root), config['task'], config['corpus_dir'], str(questions), str(self.output)],
                     'corpus_check')
            checked = self.output / 'reader-input.jsonl'
            if checked.exists():
                evidence = checked
            self.run([config['vllm_python'], str(Path(__file__).with_name('sealed_reader.py')),
                      '--questions', str(questions), '--evidence', str(evidence), '--out', str(prediction),
                      '--gateway', 'http://local', '--task', config['task']], 'reader')
        self.run([config['base_python'], '-m', 'tasks.score', '--task', config['task'],
                  '--pred', str(prediction), '--gold', str(questions), '--out', str(self.output / 'scores.json')], 'score')
        scores = json.loads((self.output / 'scores.json').read_text())
        if scores['n'] != config['dev_count']:
            raise RuntimeError('Scorer did not account for complete dev set')
        sys.path.insert(0, str(self.root))
        from sealed_checks import check_health, REVISION
        audit_result = self.audit_gateway()
        if config['response_mode'] == 'evidence':
            check_health(self.output, {r['qid'] for r in records}, scores, audit_result)
        retrieval = json.loads(Path(str(prediction) + '.summary.json').read_text())
        return {'state': 'valid', 'score': scores['primary'], 'n': scores['n'],
                'latency_mean': retrieval['latency_mean'], 'gateway_audit': 'passed',
                'n_invalid': scores['n_invalid'], 'primary_metric': scores['primary_metric'],
                'elapsed': time.time() - self.started, 'dev_sha256': config['dev_sha256'],
                'shared_reader': True, 'validation_revision': REVISION}


def main():
    root, version, output = sys.argv[1:]
    output = Path(output)
    ticks = Path('/proc/self/stat').read_text().rsplit(')', 1)[1].split()[19]
    atomic_json(output / 'lease.json', {'pid': os.getpid(), 'start_ticks': ticks})
    runner = None
    try:
        runner = Attempt(Queue(root), version, output)
        result = runner.evaluate()
    except InfrastructureFailure as error:
        result = {'state': 'infrastructure_failure', 'reason': str(error)}
    except TimeoutError as error:
        result = {'state': 'incomplete', 'reason': str(error)}
    except ResourceExceeded as error:
        result = {'state': 'resource_exceeded', 'reason': str(error)}
    except Exception as error:
        result = {'state': 'failed', 'reason': str(error)}
    finally:
        if runner:
            runner.cleanup()
    atomic_json(output / 'result.json', result)


if __name__ == '__main__':
    main()
