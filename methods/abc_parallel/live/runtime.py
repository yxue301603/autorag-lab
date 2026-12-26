import json
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from urllib.parse import urlparse

from forest import Forest
from version_queue import atomic_json, manifest

C = Path(__file__).resolve().parent.parent
B = C / 'bench'


def start(task):
    import psutil
    run = B / 'runs' / task
    records = B / 'records' / task
    root = records / 'forest'
    if root.exists():
        raise RuntimeError('Existing control state requires recovery instead of new development')
    gpu = subprocess.check_output([str(B / 'envs/vllm/bin/python'), '-c',
        'import torch; assert torch.cuda.device_count()==1; print(torch.cuda.get_device_properties(0).uuid)'], text=True).strip()
    if not gpu.startswith('GPU-'):
        gpu = 'GPU-' + gpu
    free_gpu = int(subprocess.check_output(['nvidia-smi','--id='+gpu,'--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip())
    cpus = sorted(os.sched_getaffinity(0))
    validation_cpus = cpus
    task_end = float(os.environ['PARALLEL_TASK_END_EPOCH'])
    deadline = int((run / 'task/.deadline').read_text())
    drain = task_end - 20700
    if drain <= deadline:
        raise RuntimeError('Insufficient lease for development and official audit/readers')
    splits = json.loads((C/'jobs/split-manifest.json').read_text())[task]
    config = dict(test_path=str(C/'sealed'/task/'test.jsonl'), test_count=splits['test_count'],
        test_sha256=splits['test_sha256'], cards_sha256=hashlib.sha256((C/'catalog/cards_v2.json').read_bytes()).hexdigest(), upstream_root=str(B), run_path=str(run), task=task,
        build_gateway=os.environ['LLM_BASE_URL'].removesuffix('/v1'),
        vllm_python=str(B/'envs/vllm/bin/python'), base_python=str(B/'envs/rag-base/bin/python'),
        response_mode='evidence', corpus_dir=str(run/'task/corpus'),
        budget_calls=int(os.environ['BUDGET_CALLS']), budget_tokens=int(os.environ['BUDGET_TOKENS']), budget_seconds=int(os.environ['BUDGET_SECONDS']),
        development_deadline=deadline, drain_deadline=drain, gpu_uuid=gpu,
        branches_path=str(run/'branches'), control_socket='/tmp/abc-1226-'+str(os.getuid())+'-'+task+'/api.sock',
        validation_cpu_ids=validation_cpus, validation_cpu_budget=len(validation_cpus),
        validation_ram_mb_budget=min(psutil.virtual_memory().available//(1024*1024), int(os.environ['ABC_RAM_MB'])),
        validation_gpu_mb_budget=max(0, free_gpu-4096), ram_headroom_mb=2048, gpu_headroom_mb=2048,
        )
    from port_guard import listener_pids
    owners = listener_pids(urlparse(config['build_gateway']).port)
    if len(owners)!=1 or None in owners or str(records/'gateway_build.jsonl') not in psutil.Process(next(iter(owners))).cmdline():
        raise RuntimeError('Build gateway listener belongs to another task')
    Forest.initialize(root,config).db.close()
    with (records/'forest_controller.log').open('w') as log:
        child = subprocess.Popen([sys.executable,str(C/'live/controller.py'),str(root)],stdout=log,stderr=subprocess.STDOUT)
    atomic_json(records/'forest_controller.json',{'pid':child.pid})
    for _ in range(60):
        if child.poll() is not None:
            raise RuntimeError('Control process exited during startup')
        if Path(config['control_socket']).exists():
            break
        time.sleep(.5)
    else:
        raise RuntimeError('Control socket not ready')
    prompt = records/'prompt.txt'
    prompt.chmod(0o644)
    with prompt.open('a') as stream:
        stream.write('\nResource ceilings for all concurrent build and validation work: '+json.dumps({key:config[key] for key in
            ('validation_cpu_budget','validation_ram_mb_budget','validation_gpu_mb_budget')})+'\n')
    print(json.dumps({'development_deadline':deadline,'drain_deadline':drain,'controller':child.pid}))


def finish(task):
    run = B/'runs'/task
    records = B/'records'/task
    forest = Forest(records/'forest')
    # Agent early exit closes new admissions immediately and can select its already chosen snapshot.
    # Selection never waits on a timestamp check and never ranks incomparable question sets.
    # An admitted large snapshot may still hold the transactional writer lock.
    forest.db.execute('PRAGMA busy_timeout=1800000')
    forest.close('agent_phase_ended')
    while any(row['state'] in ('queued','running') for row in forest.jobs()):
        heartbeat = json.loads((forest.root/'heartbeat.json').read_text())
        if time.time()-heartbeat['time']>120:
            # If an older controller exited while an admission committed, the
            # controller lock is free. Only resume a closed queue on this node.
            import fcntl
            with (forest.root/'controller.lock').open('a') as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    if time.time()-heartbeat['time'] > 300:
                        raise RuntimeError('Controller unresponsive while holding lock')
                else:
                    if time.time() >= forest.config['drain_deadline']:
                        raise RuntimeError('Drain deadline passed with a stale controller')
                    fcntl.flock(lock, fcntl.LOCK_UN)
                    with (records/'forest_controller_recovery.log').open('a') as log:
                        proc = subprocess.Popen([sys.executable,str(C/'live/controller.py'),str(forest.root)],
                                                stdout=log, stderr=subprocess.STDOUT)
                    time.sleep(3)
                    if proc.poll() not in (None, 0):
                        raise RuntimeError('Controller recovery failed')
                    if time.time()-json.loads((forest.root/'heartbeat.json').read_text())['time'] > 120:
                        raise RuntimeError('Controller recovery has not refreshed heartbeat')
        time.sleep(3)
    selected = forest.selection()
    if selected:
        source = forest.root/'snapshots'/selected
        destination = run/'workspace'
        backup = run/'principal_workspace'
        if not backup.exists():
            destination.rename(backup)
            shutil.copytree(source,destination)
        if manifest(destination)!=manifest(source):
            raise RuntimeError('Selected snapshot materialization mismatch')
    atomic_json(records/'forest_selection.json',{'snapshot':selected,'policy':'complete_test_score_then_retrieval_latency'})
    atomic_json(records/'forest_versions.json',{'branches':[dict(row) for row in forest.db.execute('SELECT * FROM branches')],
        'snapshots':[dict(row) for row in forest.db.execute('SELECT * FROM snapshots')], 'jobs':forest.jobs(),
        'events':[dict(row) for row in forest.db.execute('SELECT * FROM events ORDER BY time')]})
    for job in forest.jobs():
        source = forest.root/'jobs'/job['id']
        target = run/'selfcheck'/job['id']
        target.mkdir(parents=True,exist_ok=True)
        for name in ('build.log',):
            if (source/name).exists():
                shutil.copy2(source/name,target/name)
    print(json.dumps({'selected':selected,'unfinished':False}))


if __name__=='__main__':
    {'start':start,'finish':finish}[sys.argv[1]](sys.argv[2])
