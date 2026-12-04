"""PondLab 0.1: read-only inventory and video validation."""
import argparse
import datetime as dt
import json
import shutil
import sqlite3
import subprocess
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

VERSION = "0.1.0"

def connect(data):
    db = sqlite3.connect(data / "pondlab.sqlite", timeout=30)
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("""CREATE TABLE IF NOT EXISTS recordings(
        path TEXT PRIMARY KEY, bytes INTEGER NOT NULL, modified REAL NOT NULL,
        status TEXT NOT NULL DEFAULT 'pending', duration REAL, codec TEXT,
        width INTEGER, height INTEGER, error TEXT)""")
    return db

def inventory(root, data):
    if not root.is_dir():
        raise ValueError("Recording directory does not exist")
    count = empty = total = 0
    with connect(data) as db:
        for p in root.rglob("*"):
            if p.suffix.lower() != ".mp4" or not p.is_file() or p.is_symlink():
                continue
            try:
                st = p.stat()
            except OSError:
                continue
            if not st.st_size:
                empty += 1
                continue
            count += 1
            total += st.st_size
            db.execute("""INSERT INTO recordings(path,bytes,modified) VALUES(?,?,?)
                ON CONFLICT(path) DO UPDATE SET bytes=excluded.bytes, modified=excluded.modified,
                status=CASE WHEN bytes!=excluded.bytes OR modified!=excluded.modified THEN 'pending' ELSE status END
                """, (str(p.relative_to(root)), st.st_size, st.st_mtime))
    return {"files": count, "empty": empty, "gib": round(total/2**30, 2)}

def probe(root, data, limit):
    if not shutil.which("ffprobe"):
        raise RuntimeError("Install FFmpeg and add ffprobe to PATH")
    results = []
    with connect(data) as db:
        rows = db.execute("SELECT path,bytes,modified FROM recordings WHERE status='pending' ORDER BY modified DESC").fetchall()
        for rel, size, modified in rows:
            if len(results) >= limit:
                break
            p = root / rel
            if dt.datetime.now().timestamp() - modified < 600:
                continue
            try:
                st = p.stat()
                if st.st_size != size or st.st_mtime != modified:
                    continue
                r = subprocess.run(["ffprobe","-v","error","-show_streams","-show_format","-of","json",str(p)], capture_output=True, text=True, timeout=30, check=True)
                info = json.loads(r.stdout)
                v = next(s for s in info["streams"] if s["codec_type"]=="video")
                duration = float(info.get("format",{}).get("duration") or v.get("duration") or 0)
                st = p.stat()
                if st.st_size != size or st.st_mtime != modified:
                    continue
                db.execute("UPDATE recordings SET status='probed',duration=?,codec=?,width=?,height=?,error=NULL WHERE path=?", (duration,v.get("codec_name"),v.get("width"),v.get("height"),rel))
                results.append({"file":rel,"seconds":duration,"codec":v.get("codec_name"),"resolution":[v.get("width"),v.get("height")]})
            except (OSError, ValueError, KeyError, StopIteration, subprocess.SubprocessError) as e:
                db.execute("UPDATE recordings SET status='failed',duration=NULL,codec=NULL,width=NULL,height=NULL,error=? WHERE path=?", (str(e)[:500],rel))
                results.append({"file":rel,"error":str(e)[:500]})
            db.commit()
    return results

def dashboard(data):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path not in ("/", "/api/status"):
                self.send_error(404)
                return
            with connect(data) as db:
                n, b = db.execute("SELECT count(*),coalesce(sum(bytes),0) FROM recordings").fetchone()
                statuses = dict(db.execute("SELECT status,count(*) FROM recordings GROUP BY status"))
                seconds = db.execute("SELECT coalesce(sum(duration),0) FROM recordings WHERE status='probed'").fetchone()[0]
            stats = {"version":VERSION,"indexed_files":n,"indexed_gib":round(b/2**30,2),"probed_hours":round(seconds/3600,2),"status":statuses,"free_gib":round(shutil.disk_usage(data).free/2**30,2),"ai":"Not enabled"}
            if self.path == "/api/status":
                body = json.dumps(stats).encode()
                mime = "application/json"
            else:
                body = ("""<!doctype html><html><meta name="viewport" content="width=device-width, initial-scale=1"><title>PondLab</title><style>body{font:16px system-ui;background:#102b30;color:#effaf7;max-width:850px;margin:40px auto;padding:20px}main{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px}article{background:#20434a;border-radius:14px;padding:20px}strong{display:block;font-size:26px;margin-top:10px}small{color:#abd2cb}</style><h1>PondLab</h1><small>Local observatory | v0.1.0</small><p>Recording inventory · AI recognition not enabled</p><main>""" + "".join("<article>"+label+"<strong>"+str(value)+"</strong></article>" for label,value in [("Indexed recordings",n),("Indexed GiB",stats["indexed_gib"]),("Probed hours",stats["probed_hours"]),("Validated metadata",statuses.get("probed",0)),("Probe failures",statuses.get("failed",0)),("Free GiB",stats["free_gib"])]) + "</main><p><small>Inventory is a snapshot. Run scan to refresh. Probed metadata does not guarantee every frame is playable.</small></p></html>").encode()
                mime = "text/html; charset=utf-8"
            self.send_response(200)
            self.send_header("Content-Type",mime)
            self.send_header("Content-Length",str(len(body)))
            self.end_headers()
            self.wfile.write(body)
    print("PondLab: http://127.0.0.1:8765",flush=True)
    ThreadingHTTPServer(("127.0.0.1",8765),Handler).serve_forever()

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--recordings", required=True, type=Path)
    p.add_argument("--data", required=True, type=Path)
    p.add_argument("command", choices=["scan","probe","serve"])
    p.add_argument("--limit",type=int,default=10)
    a=p.parse_args()
    root,data=a.recordings.resolve(),a.data.resolve()
    if root == data or root in data.parents or data in root.parents:
        p.error("Recording and application directories must be separate")
    data.mkdir(parents=True,exist_ok=True)
    if a.command=="serve":
        dashboard(data)
    else:
        print(json.dumps(inventory(root,data) if a.command=="scan" else probe(root,data,a.limit),indent=2))

if __name__=="__main__":
    main()
