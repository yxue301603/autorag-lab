"""Prepare an independent ABC campaign from the authenticated eight-task runtime."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess

ROOT = Path('/home/fit/wangchaok/WORK/xueyue/campaigns/abc-sealed-test-20261226').resolve()
BASE = ROOT.parent / 'baseline-eight-ds1214-20261225'
BENCH = ROOT / 'bench'
TASKS = tuple(json.loads((ROOT / 'jobs/split-manifest.json').read_text()))


def replace_once(path, before, after):
    text = path.read_text()
    if after in text:
        return
    if text.count(before) != 1:
        raise RuntimeError(f'Unexpected patch anchor in {path}')
    path.write_text(text.replace(before, after))


for directory in ('provider', 'tmp', 'cache', 'catalog', 'queues'):
    (ROOT / directory).mkdir(exist_ok=True)
BENCH.mkdir(exist_ok=True)
for source in (BASE / 'bench').iterdir():
    if source.name.startswith('.abc-hidden-') or source.name in ('runs', 'records', 'data', 'hidden', 'cache', '__pycache__'):
        continue
    target = BENCH / source.name
    if not target.exists():
        subprocess.run(['cp', '-a', '--reflink=auto', str(source), str(target)], check=True)
for name in ('provider.py', 'harness_proxy.py', 'harness_proxy.sh', 'run_worker.py', 'pause_worker.py', 'job.sh'):
    target = ROOT / 'live' / name
    if not (ROOT / 'jobs/runtime-copied.json').exists():
        shutil.copy2(BASE / 'live' / name, target)
(ROOT / 'jobs/runtime-copied.json').write_text('{"copied": true}')
for path in (BENCH / 'configs', BENCH / 'agents', BENCH / 'judges', BENCH / 'scripts', BENCH / 'slurm', BENCH / 'harness' / 'deepseek-harness' / 'bin', ROOT / 'live'):
    for file in path.rglob('*'):
        if file.is_symlink() or not file.is_file() or file.stat().st_size > 2000000:
            continue
        try:
            text = file.read_text()
        except UnicodeError:
            continue
        updated = text.replace(str(BASE.resolve()), str(ROOT.resolve())).replace(str(BASE), str(ROOT))
        if updated != text:
            file.write_text(updated)
venv_config = BENCH / 'harness/deepseek-harness/venv/pyvenv.cfg'
venv_config.write_text(venv_config.read_text().replace(str(BASE.resolve()), str(ROOT.resolve())))

# Share only the input data. Never inherit prior hidden/multireader outputs.
hidden = BENCH / 'hidden'
outputs = hidden / 'multireader'
if hidden.resolve().parent != BENCH.resolve() or outputs.is_symlink():
    raise RuntimeError('Existing terminal output path must be isolated before preparing a campaign')
outputs.mkdir(parents=True, mode=0o700, exist_ok=True)
if any(outputs.iterdir()):
    raise RuntimeError('Existing evaluation outputs require a distinct fresh campaign')
for target, source in [(ROOT / 'software', BASE / 'software'),
                       (BENCH / 'data/formal-v2', ROOT / 'data'),
                       (BENCH / 'hidden/formal-v2', BASE / 'bench/hidden/formal-v2')]:
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        target.symlink_to(source.resolve(), target_is_directory=True)
shutil.copy2(ROOT.parent / 'paper-abc-20261213/catalog/cards_v2.json', ROOT / 'catalog/cards_v2.json')
shutil.copy2(BASE / 'jobs/original_workers.json', ROOT / 'jobs/original_workers.json')
shutil.copy2(BASE / 'jobs/launch_budget.json', ROOT / 'jobs/launch_budget.json')

# New campaigns may copy a pre-fix template from a previous baseline.
self_check = BENCH / 'selfcheck/self_check'
if not self_check.resolve().is_relative_to(BENCH.resolve()) or self_check.is_symlink():
    raise RuntimeError('Expected a campaign-local self_check template')
questions = 'Q=${1:-$TASK/dev.jsonl}; N=${2:-0}'
if 'if [[ "$Q" != /* ]]; then' not in self_check.read_text():
    replace_once(self_check, questions,
                 questions + '\n# The scorer changes directory. Keep the same question file at every stage.\n'
                 'if [[ "$Q" != /* ]]; then Q="$(pwd -P)/$Q"; fi')
replace_once(self_check, '--questions $Q --out', '--questions "$Q" --out')
replace_once(self_check, '--gold $Q ', '--gold "$Q" ')

replace_once(BENCH / 'scripts/new_run.sh', 'cp -al $PUB/corpus $RUN/task/corpus',
             'cp -al "$(readlink -f "$PUB/corpus")" $RUN/task/corpus')
launcher = BENCH / 'slurm/run.sbatch'
replace_once(launcher, '  bash $RAGENG_ROOT/agents/run_agent.sh $RUN_ID $SYSTEM',
             f'  export BUDGET_CALLS BUDGET_TOKENS BUDGET_SECONDS\n  $VLLM_PY {ROOT}/live/runtime.py start $RUN_ID || fail forest_start\n  bash $RAGENG_ROOT/agents/run_agent.sh $RUN_ID $SYSTEM')
replace_once(launcher, '  echo "AGENT_END $(date -Is)"',
             f'  echo "AGENT_END $(date -Is)"\n  $VLLM_PY {ROOT}/live/runtime.py finish $RUN_ID || fail forest_finish')
replace_once(launcher, '$RUN/task/train.jsonl $RUN/workspace $RUN/home $RUN/selfcheck',
             '$RUN/task/train.jsonl $RUN/workspace $RUN/home $RUN/selfcheck $RUN/branches $RUN/principal_workspace')
agent = BENCH / 'agents/run_agent.sh'
replace_once(agent, 'SB_RW=($RUN/home $RUN/workspace $RUN/selfcheck)',
             'SB_RW=($RUN/home $RUN/workspace $RUN/selfcheck $RUN/branches "/tmp/abc-1226-$(id -u)-$RUN_ID")')
replace_once(agent, 'SB_ENV=(PATH=', f'SB_RO+=({ROOT}/live/client.py)\nSB_ENV=(PATH=')
job = ROOT / 'live/job.sh'
text = job.read_text().replace('pubmedqa|nq_open|hotpotqa|fever|webqsp',
                              'qasper|musique|multihop_rag|pubmedqa|nq_open|hotpotqa|fever|webqsp')
text = text.replace('case "$task" in pubmedqa) port_base=26000;',
                    'case "$task" in qasper) port_base=23000;; musique) port_base=24000;; multihop_rag) port_base=25000;; pubmedqa) port_base=26000;')
job.write_text(text)
worker = ROOT / 'live/run_worker.py'
text = worker.read_text().replace("('pubmedqa','nq_open','hotpotqa','fever','webqsp')", repr(TASKS))
text = text.replace("    assert os.environ.get('SLURM_STEP_ID','').isdigit()",
                    "    os.environ['PARALLEL_TASK_END_EPOCH'] = str(__import__('time').time() + 85000)\n    os.environ['ABC_RAM_MB'] = str(int(os.environ.get('SLURM_MEM_PER_NODE') or 240000))\n    assert os.environ.get('SLURM_STEP_ID','').isdigit()")
worker.write_text(text)
provider = ROOT / 'live/provider.py'
text = provider.read_text().replace("TASKS=('pubmedqa', 'nq_open', 'hotpotqa', 'fever', 'webqsp')", 'TASKS=' + repr(TASKS))
provider.write_text(text)

environment = dict(os.environ, RAGENG_ROOT=str(BENCH), SOFTWARE_DIR=str(ROOT / 'software'),
                   RAGENG_DATA_VERSION='formal-v2', RAGENG_EVAL_PROTOCOL='fixed-evidence-v1',
                   BUILD_SECONDS='21600', EVAL_SECONDS='14400')
for task in TASKS:
    if (BENCH / 'runs' / task).exists():
        continue
    subprocess.run(['bash', str(BENCH / 'scripts/new_run.sh'), task, task], env=environment, check=True)
    client = f'{BENCH}/envs/rag-base/bin/python {ROOT}/live/client.py --socket /tmp/abc-1226-{os.getuid()}-{task}/api.sock'
    prompt = f'''
## ABC parallel development with sealed test feedback
This extension controls development selection. The final official hidden five-reader evaluation follows the original task protocol.
Only the supplied train.jsonl is available to you. Split it into train/dev as you decide. A separate fixed test set is held by the controller. Its endpoint returns only aggregate native task score and mean retrieval latency. Maximize that score in six hours. Equal scores prefer lower retrieval latency.
Use isolated version-tree branches and immutable parent snapshots. Start with `fork`, write an executable submission/start.sh in the returned branch directory, build it, then submit `validate`. You can continue other branch work while jobs run. Fork historical snapshots to explore alternative changes. Each branch has separate files and build scratch. Stop writers before freezing a branch.
Client command prefix: {client}
Commands:
fork [--parent SNAPSHOT]
build BRANCH --cpu N --ram-mb N --gpu-mb N --command 'shell command'
validate BRANCH --cpu N --ram-mb N --gpu-mb N
freeze BRANCH
status
feedback JOB
remember --branch BRANCH --note 'change, measured result, lesson and next action'
experience
cards --query 'retrieval issue or proposed mechanism'
Online experience records this run's lessons. Consult and update it after feedback. Offline cards are a frozen cross-task literature catalogue; retrieve relevant cards when selecting a change and validate their applicability. Use the version tree, experience mechanisms and resource-admitted concurrent work as useful throughout development.
There is no fixed branch count, test count or concurrency count. Request the CPU, RAM and GPU memory needed for a job. All work shares this allocation and its Qwen generator. For build listeners use the supplied PORT. The controller starts queued work as resources allow.
Each validate freezes that branch and evaluates the entire same test set through the original evaluator, fixed Qwen reader and native scoring. The service executes without external network access, with a read-only snapshot and isolated scratch. Test inputs, labels, per-question outputs and logs stay private. Ordinary public self_check remains available for your own train/dev.
Submit an executable candidate to validate early. The final submission is automatically chosen from completed healthy full-test evaluations by score descending, retrieval time ascending, then completion order. Six hours ends new work; accepted work drains within the lease and official final-evaluation reserve. Early principal completion also closes new work and drains accepted jobs. An untested workspace cannot replace a tested candidate.
'''
    for path in (BENCH / 'records' / task / 'prompt.txt', BENCH / 'runs' / task / 'task/README.md'):
        path.chmod(0o644)
        path.write_text(path.read_text() + prompt)
        path.chmod(0o444)
    subprocess.run([str(BENCH / 'envs/rag-base/bin/python'), str(BENCH / 'scripts/freeze.py'), 'hash',
                    str(BENCH / 'runs' / task / 'task'), str(BENCH / 'records' / task / 'task_manifest.json')], check=True)
print('Prepared eight independent task workspaces')
