import pickle, numpy as np, csv
from classify import *
VAL={'K':3300,'I':2300,'B':2100,'C':1600,'S':1600,'A':1200,'R':200,'F':100,'M':50,'W':0}
PD={'1':.10,'2':.15,'3':.25,'4':.40,'5':.80}
FP={'H6','A10','K9','O9','M9','L10','M10','N7','N6','W6','Y6','Z6','Y4','T3','U3','R4','S4','Q7',
    'P11','Q11','AB3','AC7','V9','M3','M4','F10','I14'}   # icon/label false positives for contour lines
im,a=load('pages/m15-002.png'); th=pickle.load(open('threat_raw.pkl','rb'))
rows=[]
for r in range(1,17):
  for c in range(32):
    px,al=cell(im,a,c,r,inset=2)
    inside=(al>0)&~is_border(px)&(px.max(1)>30)
    if not inside.any(): continue
    p=px[inside]; q=clean(p); k,ok=classify_px(q,ECON2)
    fill=ok.sum()/px.shape[0]
    if fill<0.04: continue
    k=k[ok]; u,n=np.unique(k,return_counts=True); fr=dict(zip(u,n/len(k)))
    cl='B' if fr.get('B',0)>0.1 else max(fr,key=fr.get)
    name=COLS[c]+str(r)
    mt=(is_contour(p).mean()>0.01 or cl=='M') and name not in FP
    t=th.get((c,r),('?',0))[0]
    rows.append(dict(region=name,col=c,row=r,type=cl,value=VAL[cl],mountain=int(mt),threat=t,fill=round(fill,3)))
pickle.dump(rows,open('regions.pkl','wb'))
with open('regions.csv','w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
print(len(rows),'regions')
from collections import Counter
print(Counter(x['type'] for x in rows))
print('threat missing/river on valued:',[ (x['region'],x['type'],x['threat']) for x in rows if x['threat'] in '?w' and x['value']>0])
print('borderline fill<0.15:',[(x['region'],x['type'],x['fill']) for x in rows if x['fill']<0.15])
