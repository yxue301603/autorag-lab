import json,os,subprocess
from pathlib import Path
C=Path(__file__).resolve().parent.parent
os.environ['PATH']='/rmprog/slurm/v24.05.1/bin:'+os.environ['PATH']
try:
    result=subprocess.run(['srun','--jobid=1466839','--exclusive','--exact','--nodes=1','--ntasks=1',
        '--gres=gpu:1','--cpus-per-task=12','--time=40','--kill-on-bad-exit=1','bash',str(C/'live/gpu_smoke.sh')])
    (C/'jobs/gpu-smoke-exit.json').write_text(json.dumps({'exit_code':result.returncode}))
finally:
    subprocess.run(['ssh','g46','python3',str(C/'live/pause_worker.py'),'1466839','366354','resume','232937464'],check=True)
