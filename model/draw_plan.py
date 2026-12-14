import numpy as np, pickle, sys
from PIL import Image, ImageDraw, ImageFont
import optimiser as O
from grid import X0,Y0,P,PY
p=np.array([0.187,0.162,0.200,0.222,0.234])
B=pickle.load(open('best_plans.pkl','rb'))
F=lambda s: ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',s)
def box(c0,r0,w,h):
    return (X0+P*c0, Y0+PY*(r0-1), X0+P*(c0+w), Y0+PY*(r0-1+h))
def draw(key,title,out):
    s,l,t,acts,fac,upf=B[key]; O.UPF=1.0; pl=O.rebuild(p,acts,fac)
    base=Image.open('pages/m15-002.png').convert('RGBA')
    bg=Image.new('RGBA',base.size,(255,255,255,255)); bg.alpha_composite(base)
    img=bg.convert('RGB').convert('RGBA')
    ov=Image.new('RGBA',img.size,(0,0,0,0)); d=ImageDraw.Draw(ov)
    for a in acts:
        k=a[0]
        if k=='jet':
            _,ri,c0,r0,y=a; d.rectangle(box(c0,r0,10,10),outline=(0,90,255,255),width=7,fill=(0,90,255,28))
            cells=O.RUNWAYS[ri][1]
            for j in cells: d.rectangle(box(O.R[j]['col'],O.R[j]['row'],1,1),outline=(0,40,160,255),width=6)
        if k=='radar':
            i=a[1]; c,r=O.R[i]['col'],O.R[i]['row']
            d.rectangle(box(c-3,r-3,7,7),outline=(140,0,200,255),width=5)
            d.ellipse(box(c,r,1,1),fill=(140,0,200,230))
        if k=='battery':
            _,c0,r0,y=a; d.rectangle(box(c0,r0,3,3),outline=(255,120,0,255),width=6,fill=(255,140,0,40))
        if k=='tank':
            _,c0,r0,y=a; x0,y0,x1,y1=box(c0,r0,2,2); d.rectangle((x0+6,y0+6,x1-6,y1-6),outline=(0,150,0,255),width=6)
        if k=='drone':
            i=a[1]; x0,y0,x1,y1=box(O.R[i]['col'],O.R[i]['row'],1,1); cx,cy=(x0+x1)/2,(y0+y1)/2
            d.polygon([(cx,cy-13),(cx+13,cy),(cx,cy+13),(cx-13,cy)],fill=(230,0,120,240))
        if k=='harden':
            i=a[1]; x0,y0,x1,y1=box(O.R[i]['col'],O.R[i]['row'],1,1)
            d.rectangle((x0+3,y0+3,x1-3,y1-3),outline=(0,0,0,255),width=9)
        if k=='fort':
            for c in (1,2,3): d.rectangle(box(c,10,1,1),fill=(90,60,30,170))
    if fac:
        d.rectangle(box(18,9,2,1),fill=(230,0,120,140),outline=(230,0,120,255),width=4)
    img.alpha_composite(ov)
    W,H=img.size; canvas=Image.new('RGB',(W,H+260),(255,255,255)); canvas.paste(img.convert('RGB'),(0,90))
    dd=ImageDraw.Draw(canvas)
    dd.text((20,20),title,fill=(20,20,20),font=F(40))
    leg=[((0,90,255),'Fighter jets (10x10) + runway'),((255,120,0),'Air-defence battery (3x3)'),((0,150,0),'Tank company (2x2)'),
         ((140,0,200),'Radar (7x7)'),((230,0,120),'Interceptor drone / drone factory'),((0,0,0),'Site hardening'),((90,60,30),'Pass fortification')]
    for n,(col,txt) in enumerate(leg):
        x=30+(n%3)*680; y=H+100+(n//3)*55
        dd.rectangle((x,y,x+40,y+40),outline=col,width=7); dd.text((x+55,y+5),txt,fill=(20,20,20),font=F(26))
    canvas.save(out)
draw('best','Plan 3, maximum value: $18.0bn incl. fees, total risk-adjusted cost $47.8bn','../outputs/plan_max.png')
draw(12.5,'Plan 2, defence + healthcare money now ($2.5bn/yr): total risk-adjusted cost $49.3bn','../outputs/plan_healthcare.png')
draw('core','Plan 1, core within $1.5bn/yr: $7.15bn, total risk-adjusted cost $52.9bn','../outputs/plan_core.png')
