import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

from forest import Forest
from port_guard import reserve_port
from official_validation import Attempt, InfrastructureFailure, ResourceExceeded
from version_queue import atomic_json


def run(root, identity):
    queue = Forest(root)
    job = next(row for row in queue.jobs() if row['id'] == identity)
    output = queue.root / 'jobs' / identity
    ticks = Path('/proc/self/stat').read_text().rsplit(')', 1)[1].split()[19]
    atomic_json(output / 'lease.json', {'pid': os.getpid(), 'start_ticks': ticks})
    config = dict(queue.config)
    spec = json.loads(job['spec'])
    row = dict(job, id=job['snapshot'] or identity, snapshot='snapshots/' + (job['snapshot'] or identity))
    adapter = SimpleNamespace(root=queue.root, config=config, status=lambda _: row)
    runner = None
    try:
        if job['kind'] == 'validate':
            config.update(dev_path=spec['questions'], dev_count=spec['count'], dev_sha256=spec['questions_sha256'])
            runner = Attempt(adapter, row['id'], output)
            result = runner.evaluate()
            result['questions_sha256'] = spec['questions_sha256']
            result['selection_policy'] = 'score_then_retrieval_latency'
        else:
            runner = Attempt(adapter, row['id'], output)
            resources = json.loads((output / 'resources.json').read_text())
            os.sched_setaffinity(0, resources['cpu_ids'])
            port, lease = reserve_port()
            runner.port_leases.append(lease)
            runner.environment['FOREST_BUILD_PORT'] = str(port)
            runner.environment.update(FOREST_COMMAND=spec['command'], FOREST_TASK=str(Path(config['run_path']) / 'task'))
            runner.run(['bash', str(Path(__file__).with_name('build_job.sh')),
                        str(queue.branches / job['branch']), str(output / 'build-scratch'), config['build_gateway']], 'build')
            result = {'state': 'built'}
    except TimeoutError as error:
        result = {'state': 'incomplete', 'score': None, 'reason': str(error)}
    except InfrastructureFailure as error:
        result = {'state': 'infrastructure_failure', 'reason': str(error)}
    except ResourceExceeded as error:
        result = {'state': 'resource_exceeded', 'reason': str(error)}
    except Exception as error:
        result = {'state': 'failed', 'reason': str(error)}
    finally:
        if runner:
            runner.cleanup()
    result['completed_at'] = time.time()
    atomic_json(output / 'result.json', result)


if __name__ == '__main__':
    run(*sys.argv[1:])
