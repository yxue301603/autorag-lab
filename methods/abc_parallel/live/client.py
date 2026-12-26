import argparse
import json
import socket
import sys

p = argparse.ArgumentParser()
p.add_argument('--socket', required=True)
sub = p.add_subparsers(dest='operation', required=True)
fork = sub.add_parser('fork')
fork.add_argument('--parent')
fork.add_argument('--selected-parent')
for name in ('build', 'validate'):
    command = sub.add_parser(name)
    command.add_argument('branch')
    for resource in ('cpu', 'ram-mb', 'gpu-mb'):
        command.add_argument('--' + resource, type=int, required=True)
    if name == 'build':
        command.add_argument('--command', required=True)
sub.add_parser('freeze').add_argument('branch')
remember = sub.add_parser('remember')
remember.add_argument('--branch')
remember.add_argument('--note', required=True)
sub.add_parser('experience')
sub.add_parser('cards').add_argument('--query', required=True)
sub.add_parser('feedback').add_argument('job')
sub.add_parser('status')
args = vars(p.parse_args())
address = args.pop('socket')
with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
    connection.settimeout(1800)
    connection.connect(address)
    connection.sendall(json.dumps(args).encode() + b'\n')
    response = json.loads(connection.makefile('rb').readline())
print(json.dumps(response, ensure_ascii=False, indent=2))
sys.exit(0 if response['ok'] else 1)
