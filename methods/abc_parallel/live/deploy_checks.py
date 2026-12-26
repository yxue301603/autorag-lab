"""Checks and template updates for preparing a new campaign, without launching jobs."""
import stat


EXECUTABLES = (
    'agents/run_agent.sh', 'harness/deepseek-harness/bin/dsh', 'judges/run_judges.sh',
    'scripts/new_run.sh', 'scripts/preflight.sh', 'slurm/run.sbatch',
)


def check_destination(root):
    # Run before copying, editing paths or changing permissions.
    bench = root / 'bench'
    markers = ('jobs/protocol-manifest.json', 'jobs/continuation-owner.json')
    if any((root / name).exists() for name in markers) or any((bench / 'runs').glob('*/task/.deadline')):
        raise RuntimeError('An initialized or started campaign cannot be prepared again')
    hidden = bench / 'hidden'
    outputs = hidden / 'multireader'
    for folder in (bench, root / 'live', root / 'jobs', hidden, outputs):
        if folder.is_symlink() or folder.resolve() != folder:
            raise RuntimeError(f'Expected a campaign-local directory: {folder}')
    if outputs.exists() and any(outputs.iterdir()):
        raise RuntimeError('Existing evaluation outputs require a distinct fresh campaign')


def ensure_executable(bench):
    for name in EXECUTABLES:
        path = bench / name
        if not path.is_file() or path.resolve() != path or path.stat().st_nlink != 1:
            raise RuntimeError(f'Expected a private copy of {name}')
        mode = path.stat().st_mode
        if not mode & stat.S_IXUSR:
            path.chmod(stat.S_IMODE(mode) | stat.S_IXUSR)


def replace_once(path, before, after):
    text = path.read_text()
    if after in text:
        return
    if text.count(before) != 1:
        raise RuntimeError(f'Unexpected patch anchor in {path}')
    path.write_text(text.replace(before, after))


def adapt_launchers(live, tasks):
    job = live / 'job.sh'
    replace_once(job, 'pubmedqa|nq_open|hotpotqa|fever|webqsp',
                 'qasper|musique|multihop_rag|pubmedqa|nq_open|hotpotqa|fever|webqsp')
    replace_once(job, 'case "$task" in pubmedqa) port_base=26000;',
                 'case "$task" in qasper) port_base=23000;; musique) port_base=24000;; '
                 'multihop_rag) port_base=25000;; pubmedqa) port_base=26000;')
    worker = live / 'run_worker.py'
    replace_once(worker, "('pubmedqa','nq_open','hotpotqa','fever','webqsp')", repr(tasks))
    step = "    assert os.environ.get('SLURM_STEP_ID','').isdigit()"
    ram = "    os.environ['ABC_RAM_MB'] = str(int(os.environ.get('SLURM_MEM_PER_NODE') or 0) or 240000)"
    old_ram = "    os.environ['ABC_RAM_MB'] = str(int(os.environ.get('SLURM_MEM_PER_NODE') or 240000))"
    if old_ram in worker.read_text():
        replace_once(worker, old_ram, ram)
    replace_once(worker, step,
                 "    os.environ['PARALLEL_TASK_END_EPOCH'] = str(__import__('time').time() + 85000)\n"
                 + ram + '\n' + step)
    replace_once(live / 'provider.py', "TASKS=('pubmedqa', 'nq_open', 'hotpotqa', 'fever', 'webqsp')",
                 'TASKS=' + repr(tasks))
