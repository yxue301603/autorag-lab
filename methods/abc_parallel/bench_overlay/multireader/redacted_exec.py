"""Supervise a service with credential-redacted output and signal forwarding."""
import os
import re
import signal
import subprocess
import sys


def main():
    command = sys.argv[1:]
    if command and command[0] == '--':
        command = command[1:]
    child = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             text=True, errors='replace')
    def forward(signum, frame):
        if child.poll() is None:
            child.send_signal(signum)
    signal.signal(signal.SIGTERM, forward)
    signal.signal(signal.SIGINT, forward)
    secrets = [value for name, value in os.environ.items()
               if value and any(tag in name.upper() for tag in ('KEY', 'TOKEN', 'CAP', 'PASSWORD'))]
    for line in child.stdout:
        for value in secrets:
            line = line.replace(value, '[REDACTED]')
        line = re.sub(r'(?i)(Bearer\s+)[A-Za-z0-9._-]+', r'\1[REDACTED]', line)
        sys.stdout.write(line)
        sys.stdout.flush()
    return child.wait()


if __name__ == '__main__':
    raise SystemExit(main())
