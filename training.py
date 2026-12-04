"""Experimental candidate collection and human review. No automatic identity claims."""
import argparse
import hashlib
import html
import json
import secrets
import sqlite3
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

def db(data):
    c=sqlite3.connect(data/"review.sqlite", timeout=30)
    c.execute("PRAGMA foreign_keys=ON")
    c.execute("CREATE TABLE IF NOT EXISTS fish(id INTEGER PRIMARY KEY,name TEXT NOT NULL)")
    c.execute("""CREATE TABLE IF NOT EXISTS candidates(id TEXT PRIMARY KEY,source TEXT,box TEXT,
        status TEXT NOT NULL DEFAULT 'pending',fish_id INTEGER REFERENCES fish(id))""")
    return c

def collect(samples,data,limit):
    import cv2
    import numpy as np
    # Bootstrap proposals from local contrast and warm color; NOT a trained detector.
    # Review false positives and missed dark/pale fish before using for training.
    out=data/"crops"
    out.mkdir(exist_ok=True)
    total=0
    with db(data) as c:
        for p in sorted(samples.glob("*.jpg"))[:limit]:
            im=cv2.imread(str(p))
            if im is None: continue
            h,w=im.shape[:2]
            small=cv2.resize(im,(1280,round(h*1280/w)))
            hsv=cv2.cvtColor(small,cv2.COLOR_BGR2HSV)
            mask=cv2.inRange(hsv,np.array([0,95,65]),np.array([35,255,255])) | cv2.inRange(hsv,np.array([165,95,65]),np.array([179,255,255]))
            mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((9,9),np.uint8))
            contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
            for contour in contours:
                x,y,bw,bh=cv2.boundingRect(contour)
                if bw*bh<500 or bw*bh>small.shape[0]*1280*.35: continue
                if min(bw,bh)<12: continue
                scale=w/1280
                pad=round(max(bw,bh)*.25)
                x1=max(0,round((x-pad)*scale)); y1=max(0,round((y-pad)*scale))
                x2=min(w,round((x+bw+pad)*scale)); y2=min(h,round((y+bh+pad)*scale))
                box=[x1,y1,x2,y2]
                key=hashlib.sha256((str(p.resolve())+str(p.stat().st_mtime_ns)+str(box)).encode()).hexdigest()[:24]
                if c.execute("SELECT 1 FROM candidates WHERE id=?",(key,)).fetchone(): continue
                if cv2.imwrite(str(out/(key+".jpg")),im[y1:y2,x1:x2]):
                    c.execute("INSERT INTO candidates(id,source,box) VALUES(?,?,?)",(key,p.name,json.dumps(box)))
                    total+=1
    print(f"Collected {total} unverified proposals. These are not fish counts.")

def serve(data, samples=None):
    samples = (samples or data / "Samples").resolve()
    token=secrets.token_urlsafe(32)
    def esc(v): return html.escape(str(v),quote=True)
    class H(BaseHTTPRequestHandler):
        def reply(self,body,mime="text/html; charset=utf-8",code=200):
            if isinstance(body,str): body=body.encode()
            self.send_response(code)
            self.send_header("Content-Type",mime)
            self.send_header("Content-Length",str(len(body)))
            self.send_header("Cache-Control","no-store")
            self.send_header("X-Content-Type-Options","nosniff")
            self.end_headers()
            self.wfile.write(body)
        def do_GET(self):
            path=urlsplit(self.path).path
            if path.startswith("/frame/"):
                key=path.split("/")[-1]
                with db(data) as c:
                    row=c.execute("SELECT source FROM candidates WHERE id=?",(key,)).fetchone()
                if not row: return self.reply("Not found",code=404)
                p=samples / Path(row[0]).name
                if not p.is_file(): return self.reply("Not found",code=404)
                return self.reply(p.read_bytes(),"image/jpeg")
            if path.startswith("/crop/"):
                key=path.split("/")[-1]
                if len(key)!=24 or any(x not in "0123456789abcdef" for x in key):
                    return self.reply("Not found",code=404)
                p=data/"crops"/(key+".jpg")
                if not p.is_file(): return self.reply("Not found",code=404)
                return self.reply(p.read_bytes(),"image/jpeg")
            if path!="/": return self.reply("Not found",code=404)
            with db(data) as c:
                row=c.execute("SELECT id,source,box FROM candidates WHERE status='pending' ORDER BY rowid LIMIT 1").fetchone()
                counts=dict(c.execute("SELECT status,count(*) FROM candidates GROUP BY status"))
                fish=c.execute("SELECT id,name FROM fish ORDER BY id").fetchall()
                refs={i:c.execute("SELECT id FROM candidates WHERE fish_id=? ORDER BY rowid DESC LIMIT 3",(i,)).fetchall() for i,n in fish}
            body="""<!doctype html><meta name="viewport" content="width=device-width,initial-scale=1"><title>PondLab Training</title><style>body{background:#102b30;color:#effaf7;font:17px system-ui;max-width:850px;margin:30px auto;padding:16px}img{max-width:100%;max-height:320px}button,select,input{padding:10px;margin:6px;font:inherit}article{background:#20434a;padding:12px;margin:10px 0;border-radius:12px}.ref{max-width:120px;max-height:90px}</style><h1>PondLab Training Center</h1><p>Experimental proposals — not AI-confirmed sightings.</p>"""
            body+="<p>"+esc(counts)+"</p>"
            if row:
                key,source,box=row
                coords=json.loads(box)
                frame = samples / Path(source).name
                available=frame.is_file()
                context = f'<p>Original frame — drag a rectangle around exactly one fish.</p><canvas id="frame" style="width:100%;touch-action:none"></canvas>' if available else '<p>Original frame unavailable; do not assign ambiguous crops.</p>'
                body+=f'<article><p>Original proposal (may contain multiple fish)</p><img src="/crop/{key}">{context}<p>{esc(source)}</p><form method="post"><input type="hidden" name="box" id="box" value="{esc(json.dumps(coords)) if available else ''}"><label><input type="checkbox" name="confirmed" value="yes" required> I selected exactly one fish (required for identity or minnow)</label><input type="hidden" name="token" value="{token}"><input type="hidden" name="id" value="{key}"><label>Existing fish <select name="fish">'
                with db(data) as c:
                    from matching import suggest
                    ranked=suggest(data,c,key)
                if ranked:
                    body+='<optgroup label="Suggested matches (experimental)">'+''.join(f'<option value="{i}">{esc(n)}</option>' for score,i,n,ref in ranked)+'</optgroup>'
                body+='<option value="" selected>Choose fish</option>'+''.join(f'<option value="{i}">{esc(n)}</option>' for i,n in fish)
                body+='</select></label><button name="action" value="match">Assign existing</button><br><input name="name" maxlength="80" placeholder="Optional new fish name"><button name="action" value="new">Register new fish</button><br>'
                for action,label in [("minnow","Minnow"),("reject","Not a fish / bad crop"),("unsure","Review later")]:
                    body+=f'<button {"formnovalidate" if action!="minnow" else ""} name="action" value="{action}">{label}</button>'
                body+='</form>'
                if ranked:
                    body+='<h3>Closest reference images</h3><p>Appearance ranking only — not a confidence score. Compare against your selected fish; the original proposal may contain multiple fish.</p><div style="display:flex;gap:12px;flex-wrap:wrap">'+''.join(f'<div><img class="ref" src="/crop/{ref}"><br>{esc(n)}</div>' for score,i,n,ref in ranked)+'</div>'
                body+='</article>'
                if available:
                    body+=f"""<script>
const canvas=document.getElementById('frame'), ctx=canvas.getContext('2d'), img=new Image();
let box={json.dumps(coords)}, start=null;
function draw(){{ctx.drawImage(img,0,0);ctx.strokeStyle='#00ff99';ctx.lineWidth=Math.max(4,canvas.width/250);ctx.strokeRect(box[0],box[1],box[2]-box[0],box[3]-box[1]);}}
img.onload=()=>{{canvas.width=img.naturalWidth;canvas.height=img.naturalHeight;draw();}};
img.src='/frame/{key}';
function point(e){{let r=canvas.getBoundingClientRect();return [Math.max(0,Math.min(canvas.width,Math.round((e.clientX-r.left)*canvas.width/r.width))),Math.max(0,Math.min(canvas.height,Math.round((e.clientY-r.top)*canvas.height/r.height)))];}}
canvas.onpointerdown=e=>{{if(!img.complete||!img.naturalWidth)return;start=point(e);canvas.setPointerCapture(e.pointerId);}};
canvas.onpointermove=e=>{{if(!start)return;let p=point(e);box=[Math.min(start[0],p[0]),Math.min(start[1],p[1]),Math.max(start[0],p[0]),Math.max(start[1],p[1])];draw();}};
canvas.onpointerup=e=>{{if(!start)return;canvas.onpointermove(e);start=null;document.getElementById('box').value=JSON.stringify(box);}};
</script>"""
            else: body+='<p>No pending proposals. Collect more samples.</p>'
            for i,n in fish:
                body+=f'<article><strong>{esc(n)}</strong><br>'+''.join(f'<img class="ref" src="/crop/{k}"> ' for k, in refs[i])+'</article>'
            self.reply(body)
        def do_POST(self):
            try:
                length=int(self.headers.get("Content-Length","0"))
                if not 0<length<8192: raise ValueError("Invalid form length.")
                f=parse_qs(self.rfile.read(length).decode(),keep_blank_values=True)
                get=lambda k:f.get(k,[""])[0]
                if not secrets.compare_digest(get("token"),token): raise ValueError("Page expired after server restart. Refresh and try again.")
                key,action=get("id"),get("action")
                with db(data) as c:
                    c.execute("BEGIN IMMEDIATE")
                    if not c.execute("SELECT 1 FROM candidates WHERE id=? AND status='pending'",(key,)).fetchone(): raise ValueError("This candidate was already reviewed. Refresh to continue.")
                    fish_id=None
                    if action in ("new","match","minnow"):
                        if get("confirmed")!="yes": raise ValueError("Check the single-fish confirmation box.")
                        if not get("box"): raise ValueError("No selection available. Draw a rectangle around one fish.")
                        import cv2
                        source=c.execute("SELECT source FROM candidates WHERE id=?",(key,)).fetchone()[0]
                        im=cv2.imread(str(samples / Path(source).name))
                        if im is None: raise ValueError("Original sample could not be opened.")
                        x1,y1,x2,y2=json.loads(get("box"))
                        h,w=im.shape[:2]
                        if not all(type(v) is int for v in (x1,y1,x2,y2)) or not (0<=x1<x2<=w and 0<=y1<y2<=h) or min(x2-x1,y2-y1)<10: raise ValueError("Selection too small or outside the image. Redraw the box.")
                        if action=="match" and not get("fish"): raise ValueError("Choose an existing fish from the list first.")
                        if action=="match" and not c.execute("SELECT 1 FROM fish WHERE id=?",(int(get("fish")),)).fetchone(): raise ValueError()
                        if not cv2.imwrite(str(data/"crops"/(key+".jpg")),im[y1:y2,x1:x2]): raise ValueError("Could not save corrected crop.")
                        c.execute("UPDATE candidates SET box=? WHERE id=?",(get("box"),key))
                    if action=="new":
                        name=get("name").strip()[:80]
                        fish_id=c.execute("INSERT INTO fish(name) VALUES(?)",(name or "Unnamed fish",)).lastrowid
                        if not name: c.execute("UPDATE fish SET name=? WHERE id=?",(f"Fish {fish_id:03}",fish_id))
                    elif action=="match":
                        fish_id=int(get("fish"))
                        if not c.execute("SELECT 1 FROM fish WHERE id=?",(fish_id,)).fetchone(): raise ValueError()
                    elif action not in ("minnow","reject","unsure"): raise ValueError()
                    c.execute("UPDATE candidates SET status=?,fish_id=? WHERE id=?",("verified" if fish_id else action,fish_id,key))
                self.send_response(303);self.send_header("Location","/");self.end_headers()
            except (ValueError,sqlite3.Error,TypeError) as e:
                self.reply("<h2>Review not saved</h2><p>"+esc(str(e) or "Invalid review selection")+"</p><p><a href='/'>Return to dashboard</a></p>",code=400)
    print("Training Center: http://127.0.0.1:8766",flush=True)
    ThreadingHTTPServer(("127.0.0.1",8766),H).serve_forever()

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--samples",type=Path)
    p.add_argument("--limit",type=int,default=100)
    p.add_argument("command",choices=["collect","serve"])
    a=p.parse_args()
    a.data.mkdir(parents=True,exist_ok=True)
    if a.command=="collect":
        if not a.samples or not a.samples.is_dir(): p.error("Provide --samples directory")
        collect(a.samples,a.data,a.limit)
    else: serve(a.data,a.samples)
if __name__=="__main__": main()
