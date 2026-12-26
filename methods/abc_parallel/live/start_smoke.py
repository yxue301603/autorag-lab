import importlib.util,json,os,subprocess
from pathlib import Path
C=Path('/home/fit/wangchaok/WORK/xueyue/campaigns/abc-sealed-test-20261226').resolve()
OFFICIAL=Path('/home/fit/wangchaok/WORK/zhanghang/researchprojects/RAGEngBench').resolve()
os.environ['PATH']='/rmprog/slurm/v24.05.1/bin:'+os.environ['PATH']
spec=importlib.util.spec_from_file_location('pool',OFFICIAL/'gpu_pool/pool.py')
pool=importlib.util.module_from_spec(spec);spec.loader.exec_module(pool)
job='1466839';pid=366354; ticks='232937464'
with pool.locked(OFFICIAL/'records/gpu_pool/formal-v1-main') as state:
    assert not any(row.get('status')=='running' and row.get('worker')==job for row in state['tasks'].values())
    steps=subprocess.check_output(['squeue','--steps','-h','-j',job,'-o','%i'],text=True)
    assert not any(line.strip().split('.')[-1].isdigit() for line in steps.splitlines())
    result=subprocess.check_output(['ssh','g46','python3',str(C/'live/pause_worker.py'),job,str(pid),'pause',ticks],text=True)
    (C/'jobs/smoke-paused-worker.json').write_text(result)
with (C/'jobs/gpu-smoke.log').open('a') as log:
    child=subprocess.Popen(['python3','-B',str(C/'live/smoke_owner.py')],stdin=subprocess.DEVNULL,
        stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
print(json.dumps({'smoke_supervisor_pid':child.pid,'allocation':job}))
