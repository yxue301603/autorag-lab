import json
import os
from pathlib import Path
import signal
import sys
import time
job,pid,action,expected_start=sys.argv[1:]
p=Path('/proc')/pid
command=(p/'cmdline').read_bytes().replace(b'\0',b' ').decode()
env=dict(x.split(b'=',1) for x in (p/'environ').read_bytes().split(b'\0') if b'=' in x)
assert env.get(b'SLURM_JOB_ID',b'').decode()==job
assert 'pool.py' in command and 'formal-v1-main' in command and ' worker' in command
start=p.joinpath('stat').read_text().split()[21]
assert start==expected_start, 'Original worker identity changed'
record_path=Path(__file__).resolve().parent.parent/'jobs/paused_workers.json'
if action=='resume' and record_path.exists():
    record=json.loads(record_path.read_text()).get(job)
    if record:
        assert record['pid']==int(pid) and record['start_ticks']==start, 'Original worker identity changed'
os.kill(int(pid),signal.SIGSTOP if action=='pause' else signal.SIGCONT)
deadline=time.monotonic()+2
while True:
    state=p.joinpath('stat').read_text().split()[2]
    if action!='pause' or state in ('T','t') or time.monotonic()>=deadline:
        break
    time.sleep(.05)
if action=='pause' and state not in ('T','t'):
    os.kill(int(pid),signal.SIGCONT)
    raise RuntimeError('Worker was not immediately stoppable; resumed before queue lock release')
print(json.dumps({'job':job,'pid':int(pid),'start_ticks':start,'state':state,'action':action}))
