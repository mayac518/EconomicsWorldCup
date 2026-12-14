import numpy as np, pickle, itertools
from scipy.optimize import linprog
import optimiser as O
from war_model import simulate
p=np.array([0.187,0.162,0.200,0.222,0.234])
B=pickle.load(open('best_plans.pkl','rb'))
esc,core_acts,core_fac=pickle.load(open('escalation_plans_v2.pkl','rb'))
par=np.load('params_h7.npy'); h_C,h_T,pi0,a,j1,j2=par
O.UPF=1.0
def mats(pl):
    fixed=np.zeros(5);U=[];I=[];fee=[]
    for it in pl.items:
        k=O.YEARS.index(it['year']); u=it.get('upfront',0); ox=it.get('opex',0)
        if it['kind']=='diplomacy initiative': fixed[k]+=1.0; continue
        if it['kind']=='western pass fortification':
            up=np.zeros(5);up[k]=3.0;ins=np.zeros(5);ins[k:k+3]=1.1
        else:
            fixed[k:]+=ox; up=np.zeros(5);up[k]=u;ins=np.zeros(5)
            if u>0: ins[k:]=u*1.1/(5-k)
        U.append(up);I.append(ins);fee.append(ins.sum()-up.sum())
    return fixed,np.array(U).T,np.array(I).T,np.array(fee)
def lp(pl,caps):
    fixed,U,I,fee=mats(pl)
    r=linprog(-fee,A_ub=U-I,b_ub=np.array(caps)-fixed-I.sum(1),bounds=[(0,1)]*len(fee),method='highs')
    if r.status!=0:  # minimise max instead
        A=np.hstack([U-I,-np.ones((5,1))]); r1=linprog(np.r_[np.zeros(len(fee)),1],A_ub=A,b_ub=-fixed-I.sum(1),bounds=[(0,1)]*len(fee)+[(0,None)],method='highs')
        c=r1.x[-1]; r=linprog(-fee,A_ub=U-I,b_ub=c+1e-6-fixed-I.sum(1),bounds=[(0,1)]*len(fee),method='highs')
    x=r.x; return fixed+I@(1-x)+U@x, float(fee@(1-x))
plans={}
plans['No defence']=(O.Plan(p,factory=False),np.zeros(5))
core=O.rebuild(p,core_acts,core_fac); cc,cf=lp(core,[1.5]*5); plans['Plan 1']=(core,cc)
pl2=O.rebuild(p,B[12.5][3],B[12.5][4]); c2,f2=lp(pl2,[2.5]*5); plans['Plan 2']=(pl2,c2)
pl3=O.rebuild(p,B['best'][3],B['best'][4]); c3,f3=lp(pl3,[99]*5); c3b,_=lp(pl3,[0]*5); plans['Plan 3']=(pl3,c3b)
print('core cash',np.round(cc,3),round(cc.sum(),3),'fees',round(cf,3))
print('P2 cash',np.round(c2,2),round(c2.sum(),2),'P3 even cash',np.round(c3b,2),round(c3b.sum(),2))
escp={-1:(core,cc)}
for k in range(5):
    pl=O.rebuild(p,esc[k],core_fac); caps=[1.5 if t<k else 2.5 for t in range(5)]
    c,f=lp(pl,caps); escp[k]=(pl,c)
    print('trigger',2027+k,'cash',np.round(c,2),'total',round(c.sum(),2),'extra',round(c.sum()-cc.sum(),2))
def loss_by_year(pl):
    F=np.ones(5)
    if pl.fort is not None:
        for t in range(5):
            y=t-pl.fort
            if y>=0: F[t]=1-[0.05,0.10,0.15][min(y,2)]
    return F*((O.D[None,:]*(1-pl.A())*pl.M)*(pl.V[None,:]*pl.H)).sum(1), np.where(pl.dip,0.85,1.0)
paths=[]
for s in itertools.product([0,1],repeat=5):
    pr=pi0 if s[0] else 1-pi0
    for t in range(1,5):
        j=j1 if 2027+t<2029 else j2
        pr*= ((1-a) if s[t] else a) if s[t-1] else (j if s[t] else 1-j)
    paths.append((s,pr))
def exact(scale):
    hC,hT=h_C*scale,min(1,h_T*scale); out={}
    for name,(pl,c) in plans.items():
        L,dipf=loss_by_year(pl)
        out[name]=c.sum()+sum(pr*(np.array([hT if x else hC for x in s])*dipf*L).sum() for s,pr in paths)
    tot=0;sp=0
    for s,pr in paths:
        k=s.index(1) if 1 in s else -1; pl,c=escp[k]; L,dipf=loss_by_year(pl)
        tot+=pr*((np.array([hT if x else hC for x in s])*dipf*L).sum()+c.sum()); sp+=pr*c.sum()
    out['Escalate']=tot; out['esc spend']=sp; return out
EX={}
for sc in (0.25,0.5,1.0,1.5,2.0):
    EX[sc]=exact(sc); print(sc,{k:round(v,2) for k,v in EX[sc].items()})
# damage component at scale 1
for name,(pl,c) in plans.items(): print(name,'spend',round(c.sum(),2),'damage',round(EX[1.0][name]-c.sum(),2))
print('Esc spend',round(EX[1.0]['esc spend'],2),'damage',round(EX[1.0]['Escalate']-EX[1.0]['esc spend'],2))
# Monte Carlo outcome tables, same draws as before
n=200_000; Pp=simulate(par,n=n,seed=11); tense=np.isclose(Pp,h_T); trig=np.where(tense.any(1),tense.argmax(1),-1)
U=np.random.default_rng(11).random(Pp.shape)
def run(planmap,groups):
    L=np.zeros(n); W=np.zeros(n,int); rng=np.random.default_rng(99)
    for g,(pl,c) in planmap.items():
        sel=np.where(groups==g)[0]; dipf=np.where(pl.dip,0.85,1.0)
        F=np.ones(5)
        if pl.fort is not None:
            for t in range(5):
                y=t-pl.fort
                if y>=0: F[t]=1-[0.05,0.10,0.15][min(y,2)]
        q=O.D[None,:]*F[:,None]*(1-pl.A())*pl.M; va=pl.V[None,:]*pl.H
        war=U[sel]<Pp[sel]*dipf[None,:]; W[sel]=war.sum(1)
        for t in range(5):
            idx=sel[war[:,t]]
            for s0 in range(0,len(idx),20000):
                j=idx[s0:s0+20000]; L[j]+=(rng.random((len(j),O.N))<q[t][None,:])@va[t]
    return L,W
res={}
for name,v in plans.items():
    L,W=run({0:v},np.zeros(n,int)); res[name]=(L+v[1].sum(),W,np.full(n,v[1].sum()))
L,W=run(escp,trig); sp=np.array([escp[g][1].sum() for g in range(-1,5)])[trig+1]; res['Escalate']=(L+sp,W,sp)
w0=res['No defence'][1]
print('groups',[round(np.mean(w0==0)*100,1),round(np.mean(w0==1)*100,1),round(np.mean(w0>=2)*100,1)])
for name,(T,W,s) in res.items():
    print(f"{name:12s} nowar {T[w0==0].mean():6.1f} one {T[w0==1].mean():6.1f} two {T[w0>=2].mean():6.1f} | "+' '.join(f"{np.percentile(T,q):6.1f}" for q in (10,50,80,90,95))+f" | MCmean {T.mean():.2f}")
base=res['Plan 1'][0]
for name,(T,W,s) in res.items():
    d=T-base; print(f"vs P1 {name:12s} {d[w0==0].mean():+.1f} {d[w0==1].mean():+.1f} {d[w0>=2].mean():+.1f} cheaper {np.mean(d<0)*100:.0f}%")
pickle.dump((plans,escp,EX),open('v2_numbers.pkl','wb'))
