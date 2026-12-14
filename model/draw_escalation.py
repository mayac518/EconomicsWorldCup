import numpy as np, pickle
from PIL import Image, ImageDraw, ImageFont
import optimiser as O
from grid import X0,Y0,P,PY
p=np.array([0.187,0.162,0.200,0.222,0.234])
esc,core_acts,core_fac=pickle.load(open('escalation_plans_v2.pkl','rb'))
F=lambda s: ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',s)
def box(c0,r0,w,h): return (X0+P*c0, Y0+PY*(r0-1), X0+P*(c0+w), Y0+PY*(r0-1+h))
def dashed(d,b,col,width,dash=18,gap=12):
    x0,y0,x1,y1=b
    for (a0,b0,a1,b1) in [(x0,y0,x1,y0),(x1,y0,x1,y1),(x1,y1,x0,y1),(x0,y1,x0,y0)]:
        L=((a1-a0)**2+(b1-b0)**2)**.5; n=int(L//(dash+gap))+1
        for i in range(n):
            s=i*(dash+gap)/L; e=min(1,(i*(dash+gap)+dash)/L)
            d.line((a0+(a1-a0)*s,b0+(b1-b0)*s,a0+(a1-a0)*e,b0+(b1-b0)*e),fill=col,width=width)
def draw_act(d,a,up):
    k=a[0]; rect=(lambda b,col,w,fill=None: dashed(d,b,col,w) if up else d.rectangle(b,outline=col,width=w,fill=fill))
    if k=='jet':
        _,ri,c0,r0,y=a; rect(box(c0,r0,10,10),(0,90,255,255),7,(0,90,255,25))
        for j in O.RUNWAYS[ri][1]: d.rectangle(box(O.R[j]['col'],O.R[j]['row'],1,1),outline=(0,40,160,255),width=6)
    elif k=='radar':
        i=a[1]; c,r=O.R[i]['col'],O.R[i]['row']; rect(box(c-3,r-3,7,7),(140,0,200,255),6); d.ellipse(box(c,r,1,1),fill=(140,0,200,230))
    elif k=='battery':
        _,c0,r0,y=a; rect(box(c0,r0,3,3),(255,120,0,255),7,(255,140,0,40))
    elif k=='tank':
        _,c0,r0,y=a; x0,y0,x1,y1=box(c0,r0,2,2); rect((x0+7,y0+7,x1-7,y1-7),(0,150,0,255),7)
    elif k=='drone':
        i=a[1]; x0,y0,x1,y1=box(O.R[i]['col'],O.R[i]['row'],1,1); cx,cy=(x0+x1)/2,(y0+y1)/2
        if up: d.polygon([(cx,cy-13),(cx+13,cy),(cx,cy+13),(cx-13,cy)],outline=(230,0,120,255),width=4,fill=(255,255,255,200))
        else: d.polygon([(cx,cy-13),(cx+13,cy),(cx,cy+13),(cx-13,cy)],fill=(230,0,120,240))
    elif k=='harden':
        i=a[1]; x0,y0,x1,y1=box(O.R[i]['col'],O.R[i]['row'],1,1); d.rectangle((x0+3,y0+3,x1-3,y1-3),outline=(0,0,0,255),width=9)
base=Image.open('pages/m15-002.png').convert('RGBA')
img=Image.new('RGBA',base.size,(255,255,255,255)); img.alpha_composite(base)
ov=Image.new('RGBA',img.size,(0,0,0,0)); d=ImageDraw.Draw(ov)
for a in core_acts: draw_act(d,a,False)
for a in esc[0]:
    if a not in core_acts and a[0]!='dip': draw_act(d,a,True)
d.rectangle(box(18,9,2,1),fill=(230,0,120,140),outline=(230,0,120,255),width=4)
img.alpha_composite(ov)
W,H=img.size; cv=Image.new('RGB',(W,H+330),(255,255,255)); cv.paste(img.convert('RGB'),(0,100)); dd=ImageDraw.Draw(cv)
dd.text((20,15),'Escalate on warning: core plan (solid) + upgrade released only if tension is detected (dashed)',fill=(20,20,20),font=F(34))
dd.text((20,58),'Core $7.15bn within the $1.5bn/yr defence budget. Upgrade shown for a warning in 2027: +$5.3bn incl. $2bn diplomacy, at most $1bn a year.',fill=(70,70,70),font=F(24))
leg=[((0,90,255),'Fighter jets (10x10) at Capital Airport'),((0,150,0),'Tank company (2x2)'),
     ((140,0,200),'Radar (7x7)'),((230,0,120),'Drone / drone factory (S9-T9)'),((0,0,0),'Site hardening')]
for n,(col,txt) in enumerate(leg):
    x=30+(n%3)*680; y=H+120+(n//3)*55
    dd.rectangle((x,y,x+40,y+40),outline=col,width=7); dd.text((x+55,y+5),txt,fill=(20,20,20),font=F(26))
dashed(dd,(30,H+245,70,H+285),(60,60,60),5,dash=10,gap=6); dd.text((85,H+250),'Dashed = bought only after warning signs appear',fill=(20,20,20),font=F(26))
cv.save('../outputs/Escalate on warning plan.png')
