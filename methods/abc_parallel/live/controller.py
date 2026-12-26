from contextlib import closing
import fcntl
import json
import os
from pathlib import Path
import socketserver
import sqlite3
import subprocess
import sys
import threading
import time

from forest import Forest
from test_contract import public_result
from version_queue import atomic_json, available_resources, fits, process_alive


def api(root):
    class Handler(socketserver.StreamRequestHandler):
        def handle(self):
            db = Forest(root)
            try:
                request = json.loads(self.rfile.readline(32769))
                operation = request.pop('operation')
                if operation == 'fork':
                    value = db.fork(**request)
                elif operation in ('build', 'validate'):
                    value = db.enqueue(operation, **request)
                elif operation == 'freeze':
                    with db.transaction():
                        value = {'snapshot': db.freeze(request['branch'])}
                elif operation == 'choose':
                    raise ValueError('Final selection automatically uses score then retrieval latency')
                elif operation == 'status':
                    value = {'branches': [dict(row) for row in db.db.execute('SELECT * FROM branches')],
                             'snapshots': [dict(row) for row in db.db.execute('SELECT * FROM snapshots')],
                             'jobs': [{**{key: row[key] for key in ('id','kind','branch','snapshot','state')}, 'result': public_result(json.loads(row['result'])) if row['result'] else None} for row in db.jobs()]}
                elif operation == 'feedback':
                    job = next(row for row in db.jobs() if row['id'] == request['job'])
                    output = db.root / 'jobs' / job['id']
                    value = {'state': job['state'], 'result': public_result(json.loads(job['result'])) if job['result'] else None}
                    if job['kind'] == 'build' and (output / 'build.log').exists():
                        value['build_log_tail'] = (output / 'build.log').read_text(errors='replace')[-20000:]
                elif operation == 'remember':
                    db.open()
                    note = request.get('note', '')
                    if not isinstance(note, str) or not note.strip():
                        raise ValueError('A nonempty experience note is required')
                    db.event('online_experience', {'branch': request.get('branch'), 'note': note})
                    value = {'saved': True}
                elif operation == 'experience':
                    value = {
                        'notes': [json.loads(row['payload']) for row in db.db.execute("SELECT payload FROM events WHERE event='online_experience' ORDER BY time")],
                        'measurements': [
                            {'branch': row['branch'], 'snapshot': row['snapshot'],
                             'result': public_result(json.loads(row['result']))}
                            for row in db.jobs() if row['kind'] == 'validate' and row['result']
                        ],
                    }
                elif operation == 'cards':
                    from offline_cards import lookup
                    value = lookup(db, request.get('query', ''))
                else:
                    raise ValueError('Unknown operation')
                response = {'ok': True, 'result': value}
            except Exception as error:
                response = {'ok': False, 'error': type(error).__name__}
            finally:
                db.db.close()
            self.wfile.write(json.dumps(response).encode() + b'\n')
    forest = Forest(root)
    address = Path(forest.config['control_socket'])
    if address.exists():
        address.unlink()
    server = socketserver.ThreadingUnixStreamServer(str(address), Handler)
    server.daemon_threads = True
    os.chmod(address, 0o600)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    forest.db.close()
    return server


def serve(root):
    queue = Forest(root)
    with closing(queue.db), (queue.root / 'controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        server = api(root)
        try:
            dispatch(queue, root)
        finally:
            server.shutdown()
            server.server_close()


def dispatch(queue, root):
    children = {}
    while True:
        for row in queue.jobs():
            if row['state'] != 'running':
                continue
            folder = queue.root / 'jobs' / row['id']
            if row['id'] in children:
                children[row['id']].poll()
            if process_alive(folder):
                continue
            if not (folder / 'result.json').exists():
                if time.time() - folder.stat().st_mtime < 30:
                    continue
                result = {'state': 'incomplete', 'reason': 'runner exited without result; preserve evidence'}
            else:
                result = json.loads((folder / 'result.json').read_text())
            with queue.transaction():
                queue.db.execute('UPDATE jobs SET state=?,result=? WHERE id=?', (result['state'], json.dumps(result), row['id']))
                queue.event('completed', {'job': row['id'], **result})
        now = time.time()
        if now >= queue.config['drain_deadline']:
            with queue.transaction():
                queue.db.execute("UPDATE jobs SET state='incomplete',result=? WHERE state='queued'",
                    (json.dumps({'state': 'incomplete', 'reason': 'drain deadline', 'score': None}),))
        running = [row for row in queue.jobs() if row['state'] == 'running']
        measured = available_resources(queue.config)
        for row in queue.jobs():
            if row['state'] != 'queued' or not fits(row, running, queue.config, measured):
                continue
            folder = queue.root / 'jobs' / row['id']
            occupied = set()
            for active in running:
                occupied.update(json.loads((queue.root / 'jobs' / active['id'] / 'resources.json').read_text())['cpu_ids'])
            cpu_ids = [cpu for cpu in queue.config['validation_cpu_ids'] if cpu not in occupied][:row['cpu']]
            atomic_json(folder / 'resources.json', {'cpu_ids': cpu_ids})
            with queue.transaction():
                queue.db.execute("UPDATE jobs SET state='running' WHERE id=?", (row['id'],))
            with (folder / 'runner.log').open('w') as log:
                child = subprocess.Popen([sys.executable, str(Path(__file__).with_name('run_job.py')), str(root), row['id']],
                    stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            children[row['id']] = child
            running.append(row)
            for key in ('ram_mb', 'gpu_mb'):
                measured[key] -= row[key]
        atomic_json(queue.root / 'heartbeat.json', {'time': time.time(), 'running': [row['id'] for row in running]})
        closed = now >= queue.config['development_deadline'] or queue.db.execute("SELECT 1 FROM settings WHERE key='closed'").fetchone()
        if closed and not any(row['state'] in ('queued', 'running') for row in queue.jobs()):
            # Serialize final shutdown with an admission copying its snapshot.
            # A reader alone cannot see its uncommitted job row.
            queue.db.execute('PRAGMA busy_timeout=1000')
            try:
                with queue.transaction():
                    queue.db.execute("INSERT OR IGNORE INTO settings VALUES ('closed','deadline')")
                    empty = not any(row['state'] in ('queued', 'running') for row in queue.jobs())
            except sqlite3.OperationalError as error:
                if 'locked' not in str(error).lower():
                    raise
                continue
            finally:
                queue.db.execute('PRAGMA busy_timeout=120000')
            if empty:
                return
        time.sleep(2)


if __name__ == '__main__':
    serve(sys.argv[1])
