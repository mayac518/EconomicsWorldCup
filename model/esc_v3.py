import numpy as np, pickle, time
from scipy.optimize import linprog
import optimiser as O
p=np.array([0.187,0.162,0.200,0.222,0.234])
_B=pickle.load(open('best_plans.pkl','rb')); core_acts,core_fac=_B['core'][3],_B['core'][4]
par=np.load('params_h7.npy'); h_C,h_T,pi0,a,j1,j2=par
def cond_tense(k):
    out=p.copy(); pT=1.0
    for t in range(k,5):
        if t>k:
            j=j1 if 2027+t<2029 else j2
            pT=pT*(1-a)+(1-pT)*j
        out[t]=pT*h_T+(1-pT)*h_C
    return out
def mats(items):
    fixed=np.zeros(5);U=[];I=[];fee=[]
    for it in items:
        k=O.YEARS.index(it['year']); u=it.get('upfront',0); ox=it.get('opex',0)
        if it['kind']=='diplomacy initiative': fixed[k]+=1.0; continue
        if it['kind']=='western pass fortification':
            up=np.zeros(5);up[k]=3.0;ins=np.zeros(5);ins[k:k+3]=1.1
        else:
            fixed[k:]+=ox; up=np.zeros(5);up[k]=u;ins=np.zeros(5)
            if u>0: ins[k:]=u*1.1/(5-k)
        U.append(up);I.append(ins);fee.append(ins.sum()-up.sum())
    return fixed,np.array(U).T,np.array(I).T,np.array(fee)
def feasible(items,caps):
    fixed,U,I,fee=mats(items)
    r=linprog(-fee,A_ub=U-I,b_ub=np.array(caps)-fixed-I.sum(1),bounds=[(0,1)]*len(fee),method='highs')
    if r.status!=0: return None
    x=r.x; return fixed+I@(1-x)+U@x
esc={}
for k in range(5):
    t0=time.time()
    caps=[1.5 if t<k else 2.5 for t in range(5)]
    pk=cond_tense(k); O.MINK=k; O.UPF=1.1
    acts=list(core_acts); pl=O.rebuild(pk,acts,core_fac)
    while True:
        C=pl.contrib(); Wb=pl.W()*pl.H*pl.M
        c=O.cand_policy(pl,C)+O.cand_jets(pl,C,Wb)+O.cand_battery(pl,C,Wb)+O.cand_tank(pl,C)+O.cand_harden(pl,C)+O.cand_drone(pl,C,Wb)+O.cand_radar(pl,C,Wb)
        c=sorted(c,key=lambda z:-(z[0]+z[1])/z[1])
        chosen=None
        for net,cost,act in c[:400]:
            trial=O.rebuild(pk,acts+[act],core_fac)
            if feasible(trial.items,caps) is not None:
                chosen=act; break
        if chosen is None: break
        acts.append(chosen); pl=O.rebuild(pk,acts,core_fac)
    # removal pass (free headroom), then one more add round already handled by loop
    esc[k]=acts
    O.UPF=1.0; plx=O.rebuild(p,acts,core_fac); cash=feasible(plx.items,caps)
    kinds={}
    for it in plx.items[len(O.rebuild(p,core_acts,core_fac).items):]: kinds[it['kind']]=kinds.get(it['kind'],0)+1
    print(2027+k,'cash',np.round(cash,2),'extra',round(cash.sum()-7.145,2),kinds,f'{time.time()-t0:.0f}s',flush=True)
O.MINK=0
pickle.dump((esc,core_acts,core_fac),open('escalation_plans_v2.pkl','wb'))
