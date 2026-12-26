"""Node-local advisory port leases and process ownership checks."""
import fcntl
import os
from pathlib import Path
import socket


def reserve_port():
    directory = Path('/tmp') / ('autorag-parallel-ports-' + str(os.getuid()))
    directory.mkdir(mode=0o700, exist_ok=True)
    while True:
        with socket.socket() as listener:
            listener.bind(('127.0.0.1', 0))
            port = listener.getsockname()[1]
            lease = (directory / str(port)).open('a')
            try:
                fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return port, lease
            except BlockingIOError:
                lease.close()


def listener_pids(port):
    import psutil
    return {connection.pid for connection in psutil.net_connections(kind='tcp')
            if connection.status == psutil.CONN_LISTEN and connection.laddr.port == port}


def require_owner(port, pid):
    if listener_pids(port) != {pid}:
        raise RuntimeError('Listener ownership mismatch on port ' + str(port))
