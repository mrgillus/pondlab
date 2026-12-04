"""Local neural multi-fish preview. Outputs are guesses, never census records."""
import argparse, json, sqlite3
from pathlib import Path
import cv2
import numpy as np
import torch
from PIL import Image
from transformers import Owlv2Processor, Owlv2ForObjectDetection
from torchvision.ops import nms
from matching import descriptor, distance

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--samples",type=Path,required=True)
    p.add_argument("--limit",type=int,default=16)
    p.add_argument("--threshold",type=float,default=.25)
    a=p.parse_args()
    out=a.data/"AIPreviewV2"
    out.mkdir(exist_ok=True)
    cache=a.data/"Models"
    cache.mkdir(exist_ok=True)
    device="cuda" if torch.cuda.is_available() else "cpu"
    print("Inference device:",device,flush=True)
    model_id="google/owlv2-base-patch16-ensemble"
    processor=Owlv2Processor.from_pretrained(model_id,cache_dir=cache)
    model=Owlv2ForObjectDetection.from_pretrained(model_id,cache_dir=cache).to(device).eval()
    refs=[]; minnow_refs=[]
    with sqlite3.connect(a.data/"review.sqlite") as c:
        for name,key in c.execute("SELECT f.name,c.id FROM fish f JOIN candidates c ON c.fish_id=f.id WHERE c.status='verified'"):
            d=descriptor(a.data/"crops"/(key+".jpg"))
            if d is not None: refs.append((name,d))
        for key, in c.execute("SELECT id FROM candidates WHERE status='minnow'"):
            d=descriptor(a.data/"crops"/(key+".jpg"))
            if d is not None: minnow_refs.append(d)
    prompts=["a fish underwater","a koi fish","a goldfish","a small minnow","a frog underwater","a duck underwater"]
    files=sorted(a.samples.glob("*.jpg"))[:a.limit]
    for pth in files:
        im=cv2.imread(str(pth))
        if im is None: continue
        h,w=im.shape[:2]
        boxes=[]; scores=[]; labels=[]
        # Full frame plus overlapping tiles preserve small fish detail.
        for x,y,x2,y2 in [(0,0,w,h),(0,h//3,3*w//5,h),(2*w//5,h//3,w,h)]:
            tile=im[y:y2,x:x2]
            image=Image.fromarray(cv2.cvtColor(tile,cv2.COLOR_BGR2RGB))
            inputs=processor(text=[prompts],images=image,return_tensors="pt").to(device)
            with torch.inference_mode():
                result=processor.post_process_object_detection(model(**inputs),threshold=a.threshold,target_sizes=torch.tensor([[tile.shape[0],tile.shape[1]]],device=device))[0]
            for b,s,l in zip(result["boxes"].cpu().tolist(),result["scores"].cpu().tolist(),result["labels"].cpu().tolist()):
                b=[max(0,min(w,b[0]+x)),max(0,min(h,b[1]+y)),max(0,min(w,b[2]+x)),max(0,min(h,b[3]+y))]
                bw,bh=b[2]-b[0],b[3]-b[1]
                if min(bw,bh)<15 or bw*bh>w*h*.18 or bw>w*.65 or bh>h*.70: continue
                if bw/bh>12 or bh/bw>12: continue
                # Reject tile-sized detections and timestamp overlays.
                if bw>(x2-x)*.90 and bh>(y2-y)*.90: continue
                if b[3]<h*.13 and b[2]<w*.30: continue
                boxes.append(b);scores.append(s);labels.append(l)
        keep=nms(torch.tensor(boxes,dtype=torch.float32),torch.tensor(scores),.35).tolist() if boxes else []
        # Suppress nested detections of body parts as well as ordinary IoU duplicates.
        selected=[]
        for i in keep:
            b=boxes[i]
            duplicate=False
            for j in selected:
                q=boxes[j]
                overlap=max(0,min(b[2],q[2])-max(b[0],q[0]))*max(0,min(b[3],q[3])-max(b[1],q[1]))
                area=min((b[2]-b[0])*(b[3]-b[1]),(q[2]-q[0])*(q[3]-q[1]))
                if area and overlap/area>.82: duplicate=True;break
            if not duplicate:selected.append(i)
        keep=selected
        annotated=im.copy()
        used_names=set()
        records=[]
        # Descriptor reads a temporary local JPEG; no review database writes.
        temp=out/"_working.jpg"
        for i in keep:
            x,y,x2,y2=map(int,boxes[i])
            label=prompts[labels[i]]
            guess=label
            if labels[i] in (0,1,2):
                if refs and cv2.imwrite(str(temp),im[y:y2,x:x2]):
                    d=descriptor(temp)
                    if d is not None:
                        best={}
                        for name,r in refs:
                            best[name]=min(best.get(name,1e9),distance(d,r))
                        ranked=sorted(best,key=best.get)
                        best_score=best[ranked[0]]
                        gap=best[ranked[1]]-best_score if len(ranked)>1 else 0
                        minnow_score=min((distance(d,r) for r in minnow_refs),default=1e9)
                        # Tiny or indistinct fish cannot receive a named identity.
                        if max(x2-x,y2-y)<w*.055:
                            guess="Small fish / unknown"
                        elif minnow_score+.04<best_score:
                            guess="Minnow?"
                        elif best_score<.30 and gap>.025 and ranked[0] not in used_names:
                            guess=ranked[0]+"?"
                            used_names.add(ranked[0])
                        else:
                            guess="Unknown fish"
                    else: ranked=[]
                else: ranked=[]
            else: ranked=[]
            color=(0,220,255) if labels[i] in (0,1,2) else (180,230,70)
            cv2.rectangle(annotated,(x,y),(x2,y2),color,max(2,w//900))
            scale=max(.5,w/3300)
            text=guess
            (tw,th),base=cv2.getTextSize(text,cv2.FONT_HERSHEY_SIMPLEX,scale,2)
            ty=max(th+10,y-5)
            tx=min(x,max(0,w-tw-10))
            cv2.rectangle(annotated,(tx,ty-th-8),(min(w,tx+tw+8),ty+base),color,-1)
            cv2.putText(annotated,text,(tx+4,ty-3),cv2.FONT_HERSHEY_SIMPLEX,scale,(0,0,0),2,cv2.LINE_AA)
            records.append({"box":[x,y,x2,y2],"detector_label":label,"detector_score":scores[i],"guess":guess,"alternatives":ranked[:3]})
        if temp.exists(): temp.unlink()
        cv2.imwrite(str(out/(pth.stem+"_ai.jpg")),annotated)
        (out/(pth.stem+"_ai.json")).write_text(json.dumps(records,indent=2),encoding="utf-8")
        print(pth.name,":",len(records),"proposals",flush=True)
    print("Preview saved:",out)
if __name__=="__main__": main()
