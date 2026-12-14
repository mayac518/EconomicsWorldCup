import numpy as np, pickle, itertools
import optimiser as O
p=np.array([0.187,0.162,0.200,0.222,0.234])
ri=[i for i,r in enumerate(O.RUNWAYS) if r[0]=='New runway I11-K11'][0]
cap_jet=('jet',0,16,3,0); west_jet=('jet',ri,4,6,0); fort=('fort',0)
def search(cap,upf,pwar=p,combos=True):
    O.UPF=upf; best=None
    opts=itertools.product([0,1],[0,1],[0,1]) if combos else [(0,0,0),(0,0,1)]
    for f_fort,f_west,fac in opts:
        start=[cap_jet]+([west_jet] if f_west else [])+([fort] if f_fort else [])
        if cap is not None and cap<5: start=[]
        pl,acts=O.optimise(pwar,factory=bool(fac),cap=cap,start=start)
        if cap is not None and pl.spend()>cap+1e-6: continue
        if best is None or pl.total()<best[0].total(): best=(pl,acts,bool(fac))
    return best
if __name__=='__main__':
    B={}
    for cap in (2.5,5.0,7.5,10.0,12.5,14.25,17.5):
        pl,acts,fac=search(cap,1.1)
        B[cap]=(pl.spend(),pl.exp_loss(),pl.total(),acts,fac,1.1)
        print(cap, round(pl.spend(),2), round(pl.exp_loss(),2), round(pl.total(),2), flush=True)
    # unconstrained: greedy from scratch + warm starts from capped plans
    O.UPF=1.0
    cands=[]
    pl,acts,fac=search(None,1.0); cands.append((pl,acts,fac))
    for cap in (7.5,12.5,14.25,17.5):
        pl,a2=O.optimise(p,factory=B[cap][4],start=B[cap][3]); cands.append((pl,a2,B[cap][4]))
    pl,acts,fac=min(cands,key=lambda z:z[0].total())
    B['best']=(pl.spend(),pl.exp_loss(),pl.total(),acts,fac,1.0)
    print('best', round(pl.spend(),2), round(pl.exp_loss(),2), round(pl.total(),2))
    pickle.dump(B,open('best_plans.pkl','wb'))
