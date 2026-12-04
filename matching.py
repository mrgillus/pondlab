"""Experimental appearance retrieval, not calibrated identity probabilities."""
import cv2
import numpy as np

def descriptor(path):
    im=cv2.imread(str(path))
    if im is None or min(im.shape[:2])<10: return None
    im=cv2.resize(im,(96,48))
    hsv=cv2.cvtColor(im,cv2.COLOR_BGR2HSV)
    hist=cv2.calcHist([hsv],[0,1],None,[18,8],[0,180,0,256]).ravel()
    hist=hist/max(hist.sum(),1)
    gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
    gray=cv2.createCLAHE(clipLimit=2,tileGridSize=(4,4)).apply(gray)
    spatial=cv2.resize(gray,(12,6)).astype(np.float32).ravel()/255
    spatial_flip=cv2.resize(cv2.flip(gray,1),(12,6)).astype(np.float32).ravel()/255
    return hist,spatial,spatial_flip

def distance(a,b):
    color=np.abs(a[0]-b[0]).sum()/2
    pattern=min(np.abs(a[1]-b[1]).mean(),np.abs(a[1]-b[2]).mean())
    return float(.7*color+.3*pattern)

def suggest(data,connection,key,limit=3):
    crop=data/"crops"
    q=descriptor(crop/(key+".jpg"))
    if q is None:return []
    ranked={}
    for fish_id,name,ref in connection.execute("SELECT f.id,f.name,c.id FROM fish f JOIN candidates c ON c.fish_id=f.id WHERE c.status='verified' AND c.id!=?",(key,)):
        d=descriptor(crop/(ref+".jpg"))
        if d is None:continue
        score=distance(q,d)
        if fish_id not in ranked or score<ranked[fish_id][0]:
            ranked[fish_id]=(score,fish_id,name,ref)
    return sorted(ranked.values())[:limit]
