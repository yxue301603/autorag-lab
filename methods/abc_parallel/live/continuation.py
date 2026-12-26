"""Four authorized allocations, one official run per queue, durable per-task launch intents."""
import argparse
import fcntl
import hashlib
import http.client
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import ssl
import time

C=Path(__file__).resolve().parent.parent
PREVIOUS=C.parent/'paper-protocol-ds1214-authfix-20261225'
OFFICIAL=Path('/home/fit/wangchaok/WORK/zhanghang/researchprojects/RAGEngBench').resolve()
SHARED=OFFICIAL/'records/gpu_pool/formal-v1-main'
PLAN={
 'qasper':{'job':'1466838','host':'g46','previous':None},
 'musique':{'job':'1466836','host':'g42','previous':None},
 'multihop_rag':{'job':'1466837','host':'g42','previous':None},
 'pubmedqa':{'job':'1466839','host':'g46','previous':None},
 'nq_open':{'job':'1466838','host':'g46','previous':[str(C),'qasper']},
 'hotpotqa':{'job':'1466836','host':'g42','previous':[str(C),'musique']},
 'fever':{'job':'1466837','host':'g42','previous':[str(C),'multihop_rag']},
 'webqsp':{'job':'1466839','host':'g46','previous':[str(C),'pubmedqa']},
}
os.environ['PATH']='/rmprog/slurm/v24.05.1/bin:'+os.environ['PATH']
ALLOWED_RESULTS={'evaluated_multireader','judge_flagged','workspace_over_limit'}

def read(path,default=None):
    return json.loads(path.read_text()) if path.exists() else default

def save(path,data):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,indent=2))
    tmp.replace(path)

def digest(path):
    value=hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b''):
            value.update(chunk)
    return value.hexdigest()

def steps(job):
    output=subprocess.check_output(['squeue','--steps','-h','-j',job,'-o','%i|%j'],text=True)
    return [line for line in output.splitlines() if line.split('|')[0].split('.')[-1].isdigit()]

def own_rows(task):
    state=read(C/'queues'/task/'state.json',{'tasks':{}})
    return [(key,row) for key,row in state['tasks'].items() if row['spec'].get('run_id')==task]

def previous_ready(task):
    previous=PLAN[task]['previous']
    if previous is None:
        return True,'first wave'
    root,name=Path(previous[0]),previous[1]
    result=read(root/'bench/records'/name/'run_result.json',{})
    if result.get('outcome') not in ALLOWED_RESULTS:
        return False,'predecessor lacks official final outcome'
    queue=root/'queue/state.json' if root==PREVIOUS else root/'queues'/name/'state.json'
    records=read(queue,{'tasks':{}})['tasks']
    rows=[r for r in records.values() if r['spec'].get('run_id')==name]
    if not rows or any(r['status'] in ('pending','running') for r in rows):
        return False,'predecessor queue not terminal'
    if not any(row.get('exit_code')==0 for row in rows):
        return False,'predecessor platform/agent failure requires recovery decision'
    restored=read(root/'jobs'/(PLAN[task]['job']+'.restored.json'),{})
    if not restored.get('restored'):
        return False,'predecessor original worker restore not recorded'
    return True,result['outcome']

def verify_manifest(task):
    manifest=read(C/'jobs/protocol-manifest.json')
    for relative,expected in manifest['runtime_sha256'].items():
        assert digest(C/relative)==expected,relative
    for relative,expected in manifest['protocol_sha256'].items():
        assert digest(C/'bench'/relative)==expected,relative
    for relative,expected in manifest['data'][task]['files'].items():
        assert digest(C/'bench/data/formal-v2'/task/'public'/relative)==expected,relative
    assert read(C/'jobs/preparation-tests.json',{}).get('passed')
    assert read(C/'jobs/gpu-smoke/passed.json',{}).get('passed')
    assert read(C/'jobs/gpu-smoke/sealed/passed.json',{}).get('passed')
    endpoint=read(C/'provider/endpoint.json',{})
    assert endpoint['expires']-time.time()>86400
    context=ssl.create_default_context(cafile=str(C/'provider/cert.pem'))
    for role in ('build','judge'):
        connection=http.client.HTTPSConnection(endpoint['host'],endpoint['port'],context=context,timeout=30)
        token=(C/'provider'/(task+'-'+role+'.token')).read_text().strip()
        connection.request('GET','/models',headers={'Authorization':'Bearer '+token})
        response=connection.getresponse();body=response.read();connection.close()
        assert response.status==200,'Provider '+role+' HTTP '+str(response.status)
        assert any(row.get('id')=='deepseek-flash' for row in json.loads(body)['data']),'Provider model mismatch'

def launch(task):
    plan=PLAN[task]
    job,host=plan['job'],plan['host']
    ready,reason=previous_ready(task)
    if not ready:
        return {'state':'waiting','reason':reason}
    active=steps(job)
    existing=own_rows(task)
    active_rows=[row for row in existing if row[1]['status'] in ('pending','running')]
    assert len(active_rows)<=1,'Multiple active official registrations'
    if active_rows:
        selected=active_rows[0]
        if len(existing)>1:
            previous=dict(existing).get(selected[1].get('retry_of'))
            assert previous and previous.get('followed_by')==selected[0], 'Unverified retry chain'
            assert '--eval-only' in selected[1]['spec']['argv'], 'Only frozen evaluation retries may resume'
        existing=[selected]
    elif existing:
        existing=[max(existing,key=lambda entry:entry[1].get('finished',0))]
    if existing and existing[0][1]['status']!='pending':
        state=existing[0][1]['status']
        if state=='succeeded' and (active or not read(C/'jobs'/(job+'.restored.json'),{}).get('restored')):
            state='cleaning_up'
        return {'state':state,'task_id':existing[0][0],
                'exit_code':existing[0][1].get('exit_code'),'active_steps':active}
    intent_path=C/'jobs'/(task+'.launch-intent.json')
    intent=read(intent_path,{})
    launcher=intent.get('launcher_pid')
    if launcher and Path('/proc',str(launcher)).exists():
        return {'state':'waiting','reason':'existing launcher still alive','launcher_pid':launcher}
    if active:
        return {'state':'waiting','reason':'allocation has active step','active_steps':active}
    # A previous controller may have died just after spawning srun. Never race its pending process.
    if intent.get('phase')=='spawning':
        return {'state':'blocked','reason':'interrupted spawn intent requires reconciliation'}
    verify_manifest(task)
    run=C/'bench/runs'/task
    recovery=bool(existing and '--eval-only' in existing[0][1]['spec']['argv'])
    if recovery:
        manifest=C/'bench/records'/task/'workspace_manifest.json'
        subprocess.run([str(C/'bench/envs/vllm/bin/python'),str(C/'bench/scripts/freeze.py'),
                        'verify',str(run/'workspace'),str(manifest)],check=True,stdout=subprocess.DEVNULL)
    else:
        assert not (run/'task/.deadline').exists() and not any((run/'workspace').iterdir())
    spec=importlib.util.spec_from_file_location('official_pool',OFFICIAL/'gpu_pool/pool.py')
    pool=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pool)
    original=read(C/'jobs/original_workers.json')[job]
    with pool.locked(SHARED) as shared:
        worker=shared['workers'].get(job,{})
        if worker.get('remaining',0)<87000:
            return {'state':'blocked','reason':'allocation lease too short'}
        if time.time()-worker.get('heartbeat',0)>120 or worker.get('stopped'):
            return {'state':'waiting','reason':'original worker not healthy/restored'}
        if steps(job) or any(r['status']=='running' and r.get('worker')==job for r in shared['tasks'].values()):
            return {'state':'waiting','reason':'allocation became busy'}
        save(intent_path,{'task':task,'job':job,'phase':'pausing','time':time.time()})
        output=subprocess.check_output(['ssh','-o','BatchMode=yes',host,'python3',str(C/'live/pause_worker.py'),
                job,str(original['pid']),'pause',original['start_ticks']],text=True)
        paused=json.loads(output)
    records=read(C/'jobs/paused_workers.json',{})
    records[job]=paused
    save(C/'jobs/paused_workers.json',records)
    queue=C/'queues'/task
    try:
        if not (queue/'state.json').exists():
            subprocess.run(['python3',str(OFFICIAL/'gpu_pool/pool.py'),'--queue',str(queue),'init','--formal'],check=True,stdout=subprocess.DEVNULL)
        if not existing:
            output=subprocess.check_output(['python3',str(OFFICIAL/'gpu_pool/pool.py'),'--queue',str(queue),'add-run',
                 '--root',str(C/'bench'),'--run-id',task,'--system','dsh-deepseek-reprompt','--data-version','formal-v2',
                 '--build-seconds','21600','--eval-seconds','14400','--max-seconds','85000'],text=True)
            receipt=json.loads(output)
        else:
            receipt={'task':existing[0][0],'reused_pending':True}
        save(C/'jobs'/(task+'.submission.json'),receipt)
        save(intent_path,{'task':task,'job':job,'phase':'spawning','time':time.time(),'receipt':receipt})
        with (C/'jobs'/(task+'.worker.log')).open('a') as log:
            child=subprocess.Popen(['srun','--jobid='+job,'--exclusive','--exact','--nodes=1','--ntasks=1',
                '--gres=gpu:1','--cpus-per-task=12','--kill-on-bad-exit=1','--time=1440',
                '--job-name=abc-'+task,'python3','-B',str(C/'live/run_worker.py'),task],
                stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        save(intent_path,{'task':task,'job':job,'phase':'launched','time':time.time(),'launcher_pid':child.pid,'receipt':receipt})
        time.sleep(2)
        if child.poll() is not None:
            raise RuntimeError('Exclusive step launcher exited '+str(child.returncode))
        return {'state':'launched','job':job,'launcher_pid':child.pid,'receipt':receipt}
    except BaseException:
        if not steps(job):
            subprocess.run(['ssh','-o','BatchMode=yes',host,'python3',str(C/'live/pause_worker.py'),job,
                str(original['pid']),'resume',original['start_ticks']],check=False)
        raise

def cycle():
    report={'time':time.time(),'tasks':{}}
    for task in PLAN:
        try:
            report['tasks'][task]=launch(task)
        except Exception as error:
            report['tasks'][task]={'state':'blocked','reason':type(error).__name__+': '+str(error)}
    save(C/'jobs/continuation-status.json',report)
    return report

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--watch',action='store_true')
    args=parser.parse_args()
    with (C/'jobs/continuation.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        save(C/'jobs/continuation-owner.json',{'pid':os.getpid(),'start_ticks':Path('/proc/self/stat').read_text().split()[21],
             'started':time.time(),'plan':PLAN,'maximum_active_formal_tasks':4,'maximum_scientific_runs_per_allocation':2})
        while True:
            report=cycle()
            print(json.dumps(report),flush=True)
            if not args.watch or all(v['state'] in ('succeeded','failed','cancelled','interrupted') for v in report['tasks'].values()):
                break
            time.sleep(60)
