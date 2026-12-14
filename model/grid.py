from PIL import Image; import numpy as np
COLS=[chr(65+i) for i in range(26)]+['AA','AB','AC','AD','AE','AF']
X0,Y0,P,PY=62.5,37.5,61.75,60.0
def load(f):
    im=np.array(Image.open(f).convert('RGB')).astype(int)
    a=np.array(Image.open(f.replace('-002','-003')))
    return im,a
def cell(im,a,c,r,inset=5):
    x0=int(X0+P*c)+inset; x1=int(X0+P*(c+1))-inset
    y0=int(Y0+PY*(r-1))+inset; y1=min(int(Y0+PY*r)-inset,1004)
    return im[y0:y1,x0:x1].reshape(-1,3), a[y0:y1,x0:x1].ravel()
def top(px,k=4,q=24):
    qq=(px//q)*q+q//2
    u,n=np.unique(qq,axis=0,return_counts=True); o=np.argsort(-n)[:k]
    return [(tuple(u[i]),round(n[i]/len(px),2)) for i in o]

ECON = {  # class: (rgb list)
 'K':[(204,156,36)],              # capital
 'I':[(84,84,84),(80,76,72)],     # industrial
 'C':[(228,204,180),(220,208,176)],# city
 'S':[(36,84,156)],               # reservoir
 'A':[(180,180,204)],             # airport
 'R':[(132,132,132)],             # rural
 'F':[(108,132,108)],             # forest
 'W':[(84,132,204)],              # river
 'B':[(228,156,84)],              # bridge orange
 'M':[(165,180,205),(156,180,204),(156,180,180),(180,190,210)],  # mountain pale blue
}
def classify_px(px, pal):
    keys=[];cols=[]
    for k,v in pal.items():
        for c in v: keys.append(k); cols.append(c)
    cols=np.array(cols)
    d=((px[:,None,:]-cols[None])**2).sum(2)
    i=d.argmin(1); ok=d.min(1)<22**2*3
    return np.array(keys)[i], ok
def is_border(px):  # dark red country border
    return (px[:,0]>60)&(px[:,0]<140)&(px[:,1]<50)&(px[:,2]<50)
def is_contour(px):
    return (px.max(1)<130)&(px[:,2]>px[:,0]+25)&(px[:,1]>px[:,0]+10)
