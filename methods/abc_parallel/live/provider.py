"""In-memory credential broker and per-allocation loopback relay, native DSH Messages for development and Responses for the official judges."""
import argparse
import ctypes
import hashlib
import hmac
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import resource
import secrets
import signal
import sqlite3
import ssl
import sys
import time

HERE=Path(__file__).resolve().parent
STATE=HERE.parent/"provider"
TASKS=('qasper', 'musique', 'multihop_rag', 'pubmedqa', 'nq_open', 'hotpotqa', 'fever', 'webqsp')


def read(p):
    return json.loads(p.read_text())


def save(p,value):
    tmp=p.with_suffix(".new")
    tmp.write_text(json.dumps(value))
    tmp.replace(p)


class Handler(BaseHTTPRequestHandler):
    def log_message(self,*args):
        pass

    def relay(self):
        server=self.server
        auth=self.headers.get("Authorization","") or ("Bearer "+self.headers.get("x-api-key",""))
        entry=server.routes.get(hashlib.sha256(auth.encode()).hexdigest())
        if not entry:
            self.send_error(403);return
        from urllib.parse import urlsplit
        dest=urlsplit(self.path)
        route=dest.path.removeprefix("/v1")
        is_messages=route=="/anthropic/v1/messages"
        if (self.command,route) not in (("GET","/models"),("POST","/responses"),("POST","/anthropic/v1/messages")):
            self.send_error(404);return
        size=int(self.headers.get("Content-Length","0"))
        if size<0 or size>10_000_000:
            self.send_error(413);return
        body=self.rfile.read(size)
        if self.command=="POST":
            obj=json.loads(body)
            role = entry.rsplit("-",1)[-1] if server.is_broker else server.role
            if is_messages != (role=="build"):
                self.send_error(403);return
            if obj.get("model")!="deepseek-flash":
                self.send_error(400);return
            if server.is_broker:
                with sqlite3.connect(STATE/"calls.sqlite",timeout=30) as db:
                    changed=db.execute("update quota set used=used+1 where tag=? and (cap is null or used<cap)",(entry,)).rowcount
                if not changed:
                    self.send_error(429);return
        connection=server.connection()
        started=False
        try:
            headers={"Authorization":"Bearer "+server.token,"Content-Type":"application/json",
                     "Accept":self.headers.get("Accept","*/*")}
            if is_messages:
                headers["x-api-key"]=server.token
                for h in ("anthropic-version","anthropic-beta"):
                    if self.headers.get(h):headers[h]=self.headers[h]
            connection.request(self.command,route+("?"+dest.query if dest.query else ""),body or None,headers)
            response=connection.getresponse()
            self.send_response(response.status)
            self.send_header("Content-Type",response.getheader("Content-Type","application/json"))
            self.send_header("Connection","close")
            self.end_headers()
            started=True
            header = b""
            observe = is_messages and response.status==200 and not server.is_broker
            while chunk:=response.read1(32768):
                self.wfile.write(chunk)
                self.wfile.flush()
                if observe:
                    header = (header+chunk)[:16384]
                    for line in header.splitlines():
                        if not line.startswith(b"data:"):
                            continue
                        try:
                            event=json.loads(line[5:])
                        except (ValueError, UnicodeError):
                            continue
                        model_name=(event.get("message") or {}).get("model") if event.get("type")=="message_start" else None
                        if isinstance(model_name,str):
                            try:
                                with (STATE/(server.task+"-observed-model.json")).open("x") as out:
                                    json.dump({"model":model_name,"source":"native message_start"},out)
                            except FileExistsError:
                                pass
                            observe=False
                            break
                    if len(header)>=16384: observe=False
        except (OSError,http.client.HTTPException):
            if not started:self.send_error(502)
        finally:
            connection.close()

    do_POST=relay
    do_GET=relay


def route_key(token):
    return hashlib.sha256(("Bearer "+token).encode()).hexdigest()


def daemon():
    # Read once over SSH stdin. No credential in argv, filesystem, environment or Slurm.
    resource.setrlimit(resource.RLIMIT_CORE,(0,0))
    if ctypes.CDLL(None).prctl(4,0,0,0,0)!=0:raise RuntimeError("prctl")
    key=sys.stdin.readline().strip()
    if not key.startswith("sk-"):raise ValueError("missing provider credential")
    if (STATE/"endpoint.json").exists():raise FileExistsError("broker exists")
    host=os.environ["VT_BROKER_IP"]
    server=ThreadingHTTPServer((host,0),Handler)
    ctx=ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.load_cert_chain(STATE/"cert.pem",STATE/"tls.key")
    server.socket=ctx.wrap_socket(server.socket,server_side=True)
    server.is_broker=True
    server.token=key
    server.connection=lambda:http.client.HTTPSConnection("api.deepseek.com",timeout=180)
    server.routes={}
    with sqlite3.connect(STATE/"calls.sqlite") as db:
        db.execute("create table quota(tag text primary key, used integer, cap integer)")
        for task in TASKS:
            for role,cap in (("build",None),("judge",600)):
                tag=task+"-"+role
                token=secrets.token_urlsafe(36)
                (STATE/(tag+".token")).write_text(token)
                server.routes[route_key(token)]=tag
                db.execute("insert into quota values(?,0,?)",(tag,cap))
    if os.fork():
        return
    os.setsid()
    for fd in (0,1,2):
        null=os.open("/dev/null",os.O_RDWR);os.dup2(null,fd);os.close(null)
    signal.signal(signal.SIGHUP,signal.SIG_IGN)
    expires=time.time()+7*86400
    save(STATE/"endpoint.json",dict(host=host,port=server.server_port,pid=os.getpid(),expires=expires))
    server.timeout=5
    while time.time()<expires and not all((STATE/(t+".done")).exists() for t in TASKS):
        server.handle_request()


def local(task,role):
    token=(STATE/(task+"-"+role+".token")).read_text().strip()
    endpoint=read(STATE/"endpoint.json")
    ctx=ssl.create_default_context(cafile=str(STATE/"cert.pem"))
    server=ThreadingHTTPServer(("127.0.0.1",0),Handler)
    local_token=secrets.token_urlsafe(32)
    server.routes={route_key(local_token):True}
    server.task=task
    server.role=role
    server.is_broker=False
    server.token=token
    server.connection=lambda:http.client.HTTPSConnection(endpoint["host"],endpoint["port"],context=ctx,timeout=200)
    save(Path(sys.argv[4]),dict(port=server.server_port,token=local_token))
    server.serve_forever()


if __name__=="__main__":
    os.umask(0o077)
    if sys.argv[1]=="broker":daemon()
    elif sys.argv[1]=="relay":local(sys.argv[2],sys.argv[3])
