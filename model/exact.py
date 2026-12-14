"""Exact expected values by enumerating all 32 Calm/Tense paths (no simulation noise)."""
import numpy as np, pickle, itertools
import optimiser as O
p=np.array([0.187,0.162,0.200,0.222,0.234])
B=pickle.load(open('best_plans.pkl','rb'))
esc,core_acts,core_fac=pickle.load(open('escalation_plans_v2.pkl','rb'))
par=np.load('params_h7.npy'); h_C,h_T,pi0,a,j1,j2=par
O.UPF=1.1
def loss_by_year(pl):            # expected damage per year GIVEN war, with the plan's protection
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
assert abs(sum(q for _,q in paths)-1)<1e-12
plans={'No defence':O.Plan(p,factory=False),'Plan 1':O.rebuild(p,core_acts,core_fac),
       'Plan 2':O.rebuild(p,B[12.5][3],B[12.5][4]),'Plan 3':O.rebuild(p,B['best'][3],B['best'][4])}
# Plan 3 stored at UPF 1.0; financed by instalments its spend incl fees is 16.99 (finance.py)
spend={'No defence':0,'Plan 1':plans['Plan 1'].spend(),'Plan 2':plans['Plan 2'].spend(),'Plan 3':16.99}
escp={-1:plans['Plan 1']}; [escp.__setitem__(k,O.rebuild(p,esc[k],core_fac)) for k in range(5)]
def exact(scale):
    hC,hT=h_C*scale,min(1,h_T*scale); out={}
    for name,pl in plans.items():
        L,dipf=loss_by_year(pl); ptot=0; pnone=0
        for s,pr in paths:
            hp=np.array([hT if x else hC for x in s])*dipf
            ptot+=pr*(hp*L).sum()
        out[name]=spend[name]+ptot
    tot=0; sp=0; div=0; pdiv=0
    for s,pr in paths:
        k=s.index(1) if 1 in s else -1
        pl=escp[k]; L,dipf=loss_by_year(pl)
        hp=np.array([hT if x else hC for x in s])*dipf
        tot+=pr*((hp*L).sum()+pl.spend()); sp+=pr*pl.spend()
    out['Escalate']=tot; out['esc_spend']=sp
    out['avgP']=np.mean([sum(pr*(hT if s[t] else hC) for s,pr in paths) for t in range(5)])
    # P(no war at all) under the regime model vs independent years (no defence, no diplomacy)
    out['P_nowar']=sum(pr*np.prod([1-(hT if x else hC) for x in s]) for s,pr in paths)
    pm=np.array([sum(pr*(hT if s[t] else hC) for s,pr in paths) for t in range(5)])
    out['P_nowar_indep']=np.prod(1-pm)
    return out
for sc in (0.25,0.5,1.0,1.5,2.0):
    r=exact(sc); print(sc, {k:round(v,3) for k,v in r.items()})
print('core spend',round(spend['Plan 1'],3),'P2',round(spend['Plan 2'],3))
print('per-war damage no defence', round(loss_by_year(plans['No defence'])[0][0],2))
