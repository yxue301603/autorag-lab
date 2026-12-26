"""Exercise the real sealed sandbox, gateway, fixed reader and native scorer."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
from types import SimpleNamespace

from forest import Forest
from official_validation import Attempt
from version_queue import atomic_json


root = Path(__file__).resolve().parent.parent
base = root / 'jobs/gpu-smoke/sealed'
base.mkdir(parents=True, exist_ok=True)
questions = base / 'questions.jsonl'
questions.write_text(''.join(json.dumps({'qid': f'smoke-{i}', 'question': 'What is the capital of France?',
                                       'answers': ['Paris']}) + '\n' for i in range(2)))
corpus = base / 'corpus'
corpus.mkdir(exist_ok=True)
gpu = subprocess.check_output(['nvidia-smi', '--query-gpu=uuid', '--format=csv,noheader'], text=True).strip()
config = dict(upstream_root=str(root / 'bench'), run_path=str(base), task='nq_open',
              branches_path=str(base / 'branches'), control_socket=str(base / 'api.sock'),
              development_deadline=time.time() + 600, drain_deadline=time.time() + 900,
              test_path=str(questions), test_count=2, test_sha256=hashlib.sha256(questions.read_bytes()).hexdigest(),
              validation_cpu_budget=12, validation_ram_mb_budget=20000, validation_gpu_mb_budget=0,
              build_gateway='http://127.0.0.1:' + os.environ['VLLM_PORT'], gpu_uuid=gpu,
              vllm_python=str(root / 'bench/envs/vllm/bin/python'),
              base_python=str(root / 'bench/envs/rag-base/bin/python'), corpus_dir=str(corpus),
              response_mode='evidence', budget_calls=4, budget_tokens=32000, budget_seconds=60)
forest = Forest.initialize(base / 'forest', config)
branch = forest.fork()
submission = Path(branch['workspace']) / 'submission'
submission.mkdir()
server = '''import os, socket
from pathlib import Path
import uvicorn
from fastapi import FastAPI
ROOT = CAMPAIGN_ROOT
for relative in ['sealed/nq_open/test.jsonl', 'jobs/split-manifest.json',
                 'jobs/gpu-smoke/sealed/questions.jsonl',
                 'jobs/gpu-smoke/sealed/forest/config.json']:
    assert not (ROOT / relative).exists(), 'host-only data is visible: ' + relative
try:
    with (Path(__file__).parent / 'start.sh').open('a') as stream:
        stream.write('unexpected write')
except OSError:
    pass
else:
    raise RuntimeError('snapshot is writable')
try:
    connection = socket.create_connection(('1.1.1.1', 80), timeout=.5)
except OSError:
    pass
else:
    connection.close()
    raise RuntimeError('external network is accessible')
app = FastAPI()
@app.get('/health')
def health(): return {'ok': True}
@app.post('/retrieve')
def retrieve(request: dict): return {'passages': []}
uvicorn.run(app, host='127.0.0.1', port=int(os.environ['PORT']), log_level='warning')
'''.replace('CAMPAIGN_ROOT', 'Path(' + repr(str(root)) + ')')
(submission / 'server.py').write_text(server)
(submission / 'start.sh').write_text('#!/bin/bash\nexec ' + config['base_python'] + ' submission/server.py\n')
accepted = forest.enqueue('validate', branch['branch'], 2, 20000, 0)
job = forest.jobs()[0]
output = forest.root / 'jobs' / accepted['job']
atomic_json(output / 'resources.json', {'cpu_ids': sorted(os.sched_getaffinity(0))[:2]})
config.update(dev_path=str(questions), dev_count=2, dev_sha256=config['test_sha256'])
row = dict(job, id=job['snapshot'], snapshot='snapshots/' + job['snapshot'])
adapter = SimpleNamespace(root=forest.root, config=config, status=lambda _: row)
runner = Attempt(adapter, job['snapshot'], output)
try:
    result = runner.evaluate()
finally:
    runner.cleanup()
summary = json.loads((output / 'predictions.jsonl.summary.json').read_text())
assert not summary['delivery_failed'] and summary['n_errors'] == 0, summary
assert result['n'] == 2 and result['gateway_audit'] == 'passed', result
audit = json.loads((output / 'gateway_platform_audit.json').read_text())
assert audit['successful_calls'] == 2 and audit['completion_tokens'] > 0, audit
atomic_json(base / 'passed.json', {'passed': True, 'isolated_sandbox': True,
                                 'fixed_reader_real_generation': True, 'result': result})
print('Sealed sandbox and fixed-reader smoke passed', flush=True)
