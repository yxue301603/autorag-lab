"""Host-only loopback proxy for one trusted sandbox launch. No provider capability enters the sandbox."""
import argparse
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import threading
from urllib.parse import urlsplit


def ticks(pid):
    return Path(f"/proc/{pid}/stat").read_text().rsplit(")",1)[1].split()[19]


def children(pid):
    # children is per-thread; the launcher, container, and CLI can spawn on different threads.
    for f in Path(f"/proc/{pid}/task").glob("*/children"):
        try:
            yield from map(int,f.read_text().split())
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            continue


def socket_inode(client_port,server_port):
    loop={"0100007F","0000000000000000FFFF00000100007F"}
    for table in ("/proc/net/tcp","/proc/net/tcp6"):
        try:
            rows=Path(table).read_text().splitlines()[1:]
        except FileNotFoundError:
            continue
        for row in rows:
            f=row.split()
            la,lp=f[1].split(":");ra,rp=f[2].split(":")
            if (la in loop and ra in loop and int(lp,16)==client_port and int(rp,16)==server_port
                    and f[3]=="01" and f[9]!="0"):
                return "socket:["+f[9]+"]"


def holds(pid,inode):
    for p in Path(f"/proc/{pid}/fd").iterdir():
        try:
            if os.readlink(p)==inode:return True
        except FileNotFoundError:
            continue
    return False


class Identity:
    def __init__(self,anchor,exe):
        self.anchor=anchor
        self.start=ticks(anchor)
        self.exe=exe
        self.pinned=None
        self.lock=threading.Lock()

    def accepts(self,client_port,server_port):
        with self.lock:
            try:
                if ticks(self.anchor)!=self.start:return False
                inode=socket_inode(client_port,server_port)
                if not inode:return False
                if self.pinned:
                    pid,t=self.pinned
                    try:
                        same=ticks(pid)==t
                    except FileNotFoundError:
                        same=False
                    if same:
                        return Path(f"/proc/{pid}/exe").samefile(self.exe) and holds(pid,inode)
                    self.pinned=None
                frontier=[self.anchor];seen=set()
                while frontier:
                    pid=frontier.pop()
                    if pid in seen:continue
                    seen.add(pid)
                    try:
                        if Path(f"/proc/{pid}/exe").samefile(self.exe):
                            if holds(pid,inode):
                                self.pinned=(pid,ticks(pid))
                                return True
                            # Never enroll a shell/tool or a second CLI below the trusted runtime.
                            continue
                        frontier.extend(children(pid))
                    except (PermissionError,FileNotFoundError,ProcessLookupError):
                        # Container launch helpers can be non-dumpable, but their child list is public.
                        frontier.extend(children(pid))
                return False
            except (PermissionError,FileNotFoundError,ProcessLookupError):
                return False


class Session(BaseHTTPRequestHandler):
    def log_message(self,*args):pass

    def do_POST(self):
        srv=self.server
        if urlsplit(self.path).path!=srv.route or not srv.identity.accepts(self.client_address[1],srv.server_port):
            self.send_error(403);return
        n=int(self.headers.get("Content-Length",0))
        if not 0<n<=10_000_000:
            self.send_error(413);return
        conn=http.client.HTTPConnection(srv.target.hostname,srv.target.port,timeout=210)
        headers={k:self.headers[k] for k in ("Content-Type","Accept","anthropic-version","anthropic-beta") if k in self.headers}
        headers["Authorization"]="Bearer "+srv.cap
        started=False
        try:
            conn.request("POST",self.path,self.rfile.read(n),headers)
            resp=conn.getresponse();self.send_response(resp.status)
            self.send_header("Content-Type",resp.getheader("Content-Type","application/json"))
            self.send_header("Connection","close");self.end_headers();started=True
            while buf:=resp.read1(32768):
                self.wfile.write(buf);self.wfile.flush()
        except (OSError,http.client.HTTPException):
            if not started:self.send_error(502)
        finally:conn.close()


def main():
    p=argparse.ArgumentParser()
    p.add_argument("role",choices=("build","judge"))
    p.add_argument("anchor",type=int)
    p.add_argument("portfile",type=Path)
    a=p.parse_args()
    bench=Path(__file__).resolve().parent.parent/"bench"
    pattern=("deepseek-harness/**/deepseek-harness-sdk-runtime-linux-x64" if a.role=="build"
             else "codex/**/vendor/*/bin/codex")
    matches = [p for p in (bench/"harness").glob(pattern) if "lib64" not in p.parts]
    exe, = matches
    with ThreadingHTTPServer(("127.0.0.1",0),Session) as server:
        server.identity=Identity(a.anchor,exe.resolve(strict=True))
        server.target=urlsplit(os.environ["VT_"+a.role.upper()+"_URL"])
        assert server.target.hostname=="127.0.0.1"
        server.cap=os.environ["VT_"+a.role.upper()+"_CAP"]
        server.route="/anthropic/v1/messages" if a.role=="build" else "/responses"
        server.timeout=2
        tmp=a.portfile.with_suffix(".tmp")
        tmp.write_text(str(server.server_port));tmp.replace(a.portfile)
        while True:
            try:
                if ticks(a.anchor)!=server.identity.start:break
            except (FileNotFoundError,ProcessLookupError):break
            server.handle_request()


if __name__=="__main__":main()
