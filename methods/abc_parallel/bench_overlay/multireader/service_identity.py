"""Readiness requires the current server's token, model path, and listener ownership."""
import argparse
import json
import os
from pathlib import Path
import time
import urllib.error
import urllib.request


def descendants(pid):
    found = {pid}
    pending = [pid]
    while pending:
        current = pending.pop()
        try:
            children = Path(f'/proc/{current}/task/{current}/children').read_text().split()
        except OSError:
            continue
        for child in map(int, children):
            if child not in found:
                found.add(child)
                pending.append(child)
    return found


def owns_listener(pid, port):
    inodes = set()
    for name in ['tcp', 'tcp6']:
        for line in Path(f'/proc/net/{name}').read_text().splitlines()[1:]:
            columns = line.split()
            if columns[3] == '0A' and int(columns[1].split(':')[-1], 16) == port:
                inodes.add(columns[9])
    for process in descendants(pid):
        try:
            descriptors = list(Path(f'/proc/{process}/fd').iterdir())
        except OSError:
            continue
        for descriptor in descriptors:
            try:
                target = os.readlink(descriptor)
            except OSError:
                continue
            if target.startswith('socket:[') and target[8:-1] in inodes:
                return True
    return False


def check(url, key, model, owner_pid):
    if not key:
        raise RuntimeError('Missing service authentication key')
    request = urllib.request.Request(url.rstrip('/') + '/v1/models',
                                     headers={'Authorization': 'Bearer ' + key})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(request, timeout=3) as response:
            document = json.load(response)
    except urllib.error.HTTPError as error:
        if error.code in (401, 403):
            raise RuntimeError('Service identity rejected its own key') from None
        raise
    entries = document.get('data', [])
    expected = str(Path(model).resolve())
    matches = [entry for entry in entries if entry.get('id') == 'generator'
               and str(Path(entry.get('root', '')).resolve()) == expected]
    if len(matches) != 1:
        raise RuntimeError('Service model identity mismatch')
    port = int(url.rsplit(':', 1)[1])
    if not owns_listener(owner_pid, port):
        raise RuntimeError('Listener is not owned by this service process tree')
    return True


def wait(url, key, model, owner_pid, timeout):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        proc=Path(f'/proc/{owner_pid}')
        if not proc.exists() or proc.joinpath('stat').read_text().split()[2]=='Z':
            raise RuntimeError('Service supervisor exited before readiness')
        try:
            check(url, key, model, owner_pid)
            return
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            time.sleep(2)
    raise TimeoutError('Authenticated service readiness timed out')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--url', required=True)
    parser.add_argument('--model', required=True)
    parser.add_argument('--owner-pid', required=True, type=int)
    parser.add_argument('--timeout', type=float, default=900)
    args = parser.parse_args()
    wait(args.url, os.environ.get('VLLM_API_KEY', ''), args.model, args.owner_pid, args.timeout)
    print('AUTHENTICATED_SERVICE_READY', flush=True)
