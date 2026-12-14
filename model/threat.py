from classify import *
TP={'1':[(225,228,210),(228,228,204)],'2':[(228,226,156),(228,228,156)],'3':[(230,178,108),(228,180,108)],
    '4':[(226,108,62),(204,108,84),(228,108,60)],'5':[(178,38,38),(180,36,36)],'w':[(84,132,204)],'o':[(228,156,84)]}
def threat_map(f='pages/m18-002.png'):
    im,a=load(f); out={}
    for r in range(1,17):
        for c in range(32):
            px,al=cell(im,a,c,r,inset=4)
            inside=(al>0)&~is_border(px)&(px.max(1)>30)
            if inside.mean()<0.01: continue
            q=clean(px[inside]); k,ok=classify_px(q,TP); k=k[ok]
            k=k[(k!='o')]
            if len(k)==0: continue
            u,n=np.unique(k,return_counts=True); fr=dict(zip(u,n/len(k)))
            t=[x for x in fr if x not in 'w']
            cl=max(t,key=fr.get) if t and sum(fr[x] for x in t)>0.15 else 'w'
            out[(c,r)]=(cl,round(len(k)/px.shape[0],2))
    return out
if __name__=='__main__':
    m=threat_map(); import pickle; pickle.dump(m,open('threat_raw.pkl','wb'))
    img=Image.open('pages/m18-002.png').convert('RGB')
    big=img.resize((img.width*2,img.height*2)); d=ImageDraw.Draw(big)
    font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',19)
    for (c,r),v in m.items():
        x=(X0+P*c)*2+4; y=(Y0+PY*(r-1))*2+4
        d.text((x,y),f"{COLS[c]}{r}:{v[0]}",fill=(255,255,255),font=font,stroke_width=3,stroke_fill=(0,0,0))
    big.crop((0,0,2100,2010)).resize((1400,1340)).save('pages/t_w.png')
    big.crop((2000,0,4096,2010)).resize((1397,1340)).save('pages/t_e.png')
