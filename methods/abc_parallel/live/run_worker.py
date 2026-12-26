import importlib.util
import json
import os
from pathlib import Path
import signal
import sys
import subprocess
from types import SimpleNamespace
C=Path(__file__).resolve().parent.parent
job=os.environ['SLURM_JOB_ID']
task=sys.argv[1]
assert task in ('qasper', 'musique', 'multihop_rag', 'pubmedqa', 'nq_open', 'hotpotqa', 'fever', 'webqsp')
budget=json.loads((C/'jobs/launch_budget.json').read_text())
record=json.loads((C/'jobs/paused_workers.json').read_text())[job]
original=Path('/proc')/str(record['pid'])
def restore():
    if original.exists() and original.joinpath('stat').read_text().split()[21]==record['start_ticks']:
        os.kill(record['pid'],signal.SIGCONT)
        (C/'jobs'/f'{job}.restored.json').write_text(json.dumps({'job':job,'pid':record['pid'],'restored':True}))
def stop(signum, frame):
    raise SystemExit(128 + signum)
signal.signal(signal.SIGTERM, stop)
signal.signal(signal.SIGINT, stop)
try:
    os.environ['PARALLEL_TASK_END_EPOCH'] = str(__import__('time').time() + 85000)
    os.environ['ABC_RAM_MB'] = str(int(os.environ.get('SLURM_MEM_PER_NODE') or 0) or 240000)
    assert os.environ.get('SLURM_STEP_ID','').isdigit()
    visible=os.environ.get('CUDA_VISIBLE_DEVICES','')
    assert visible and ',' not in visible, 'Expected one allocated GPU'
    os.environ.setdefault('SLURM_JOB_GPUS',os.environ.get('SLURM_STEP_GPUS',visible))
    expected={'1466836':'GPU-aa7f1abd-77bc-ca76-f7b1-0973b4d74989',
              '1466837':'GPU-16d6488e-be9b-6e18-0e96-5411933c7f3f',
              '1466838':'GPU-08257b52-9ecc-245a-428b-159baed66efe',
              '1466839':'GPU-4c5c2a5b-ffda-3b69-f64f-b8cf58f27186'}
    gpu=subprocess.check_output(['nvidia-smi','--query-gpu=uuid','--format=csv,noheader'],text=True).strip()
    compute=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
    assert gpu==expected[job], 'GPU allocation identity mismatch'
    assert not compute, 'Allocated GPU already has a compute process'
    (C/'jobs'/f'{job}.gpu-ownership.json').write_text(json.dumps({'job':job,'step':os.environ['SLURM_STEP_ID'],
        'gpu_uuid':gpu,'empty_before_start':True,'cgroup':Path('/proc/self/cgroup').read_text().strip()}))
    spec=importlib.util.spec_from_file_location('official_pool','/home/fit/wangchaok/WORK/zhanghang/researchprojects/RAGEngBench/gpu_pool/pool.py')
    pool=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pool)
    execute=pool.execute
    # This worker already occupies one exclusive Slurm step. Do not nest another GPU step.
    pool.execute=lambda queue,task,local=False: execute(queue,task,local=True)
    pool.worker(SimpleNamespace(queue=C/'queues'/task,local_test=False,lease_seconds=budget['worker_lease_seconds'],idle_seconds=2,poll_seconds=2))
finally:
    restore()
