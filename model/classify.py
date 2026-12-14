from grid import *
from PIL import ImageDraw, ImageFont
ECON2 = {
 'K':[(204,156,36)], 'I':[(84,84,84)], 'C':[(228,204,180),(220,208,176)],
 'S':[(36,84,156)], 'A':[(180,180,204)], 'R':[(132,132,132),(150,150,160)],
 'F':[(108,132,108),(132,156,120)], 'W':[(84,132,204)], 'B':[(228,156,84)],
 'M':[(156,180,204),(150,172,192),(172,190,212),(156,180,180)],
}
def clean(p):
    navy=(p[:,2]>p[:,0]+40)&(p.max(1)<140)
    white=p.min(1)>238; black=p.max(1)<30
    return p[~(is_contour(p)|navy|white|black|is_border(p))]
def econ_map(f='pages/m15-002.png'):
    im,a=load(f); out={}
    for r in range(1,17):
        for c in range(32):
            px,al=cell(im,a,c,r,inset=4)
            inside=(al>0)&~is_border(px)&(px.max(1)>30)
            if inside.mean()<0.05: continue
            p=px[inside]; mt=is_contour(p).mean()>0.01
            q=clean(p); k,ok=classify_px(q,ECON2); k=k[ok]
            if len(k)==0: cl='?'
            else:
                u,n=np.unique(k,return_counts=True); fr=dict(zip(u,n/len(k)))
                cl='B' if fr.get('B',0)>0.1 else max(fr,key=fr.get)
            out[(c,r)]=(cl,mt,round(inside.mean(),2))
    return out
def overlay(f,m,outf,fn=lambda v:v[0]+('^' if v[1] else '')):
    img=Image.open(f).convert('RGB'); d=ImageDraw.Draw(img)
    try: font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',22)
    except: font=None
    for (c,r),v in m.items():
        x=X0+P*c+6; y=Y0+PY*(r-1)+4
        d.text((x,y),fn(v),fill=(255,0,255),font=font,stroke_width=2,stroke_fill=(0,0,0))
    img.save(outf)
if __name__=='__main__':
    m=econ_map(); overlay('pages/m15-002.png',m,'pages/ov15.png')
    import pickle; pickle.dump(m,open('econ_raw.pkl','wb'))
