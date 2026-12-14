"""War-damage simulation for Centerland (no defence baseline)."""
import pickle, numpy as np
from collections import defaultdict
from war_model import simulate
R=pickle.load(open('regions.pkl','rb'))
PD={'1':.10,'2':.15,'3':.25,'4':.40,'5':.80}
v=np.array([x['value'] for x in R],float)/1000   # $bn
d=np.array([PD.get(x['threat'],0) for x in R])
names=[x['region'] for x in R]; types=[x['type'] for x in R]
TN={'K':'Capital','I':'Industrial','B':'Bridge','C':'City','S':'Reservoir','A':'Airport','R':'Rural','F':'Forest','M':'Mountain','W':'River'}

def report():
    print(f"Regions: {len(R)}  Total value: ${v.sum():.1f}bn")
    el=v*d; print(f"Expected loss GIVEN war: ${el.sum():.2f}bn  (sd {np.sqrt((v**2*d*(1-d)).sum()):.2f}bn)")
    agg=defaultdict(lambda:[0,0,0])
    for t,vi,ei in zip(types,v,el): a=agg[TN[t]]; a[0]+=1; a[1]+=vi; a[2]+=ei
    print(f"{'type':11s} n   value$bn  E[loss|war]$bn  share")
    for k,(n,vv,ee) in sorted(agg.items(),key=lambda z:-z[1][2]):
        print(f"{k:11s}{n:3d} {vv:9.1f} {ee:14.2f} {ee/el.sum():6.1%}")
    print("Top 15 regions by expected loss given war:")
    o=np.argsort(-el)[:15]
    for i in o: print(f"  {names[i]:5s} {TN[types[i]]:10s} ${v[i]:.1f}bn  p={d[i]:.0%}  E=${el[i]:.2f}bn")
    return el

def simulate_losses(p_params, n=200_000, seed=7):
    rng=np.random.default_rng(seed)
    P=simulate(p_params,n=n,seed=seed)          # per-path annual war probabilities
    war=rng.random(P.shape)<P                      # did war break out (path, year)
    nw=war.sum()
    loss_ev=np.empty(nw)
    B=20000
    for s in range(0,nw,B):                        # damage for each war event
        m=min(B,nw-s); hit=rng.random((m,len(v)))<d
        loss_ev[s:s+m]=hit@v
    L=np.zeros(P.shape); L[war]=loss_ev
    return P,war,L

if __name__=='__main__':
    el=report()
    p=np.load('params_h7.npy')
    P,war,L=simulate_losses(p)
    tot=L.sum(1)
    print("\n5-year simulation, no defence (200k runs):")
    print(f"  P(no war at all)        {np.mean(war.sum(1)==0):.1%}")
    print(f"  P(war in >=2 years)     {np.mean(war.sum(1)>=2):.1%}")
    print(f"  Expected 5-yr loss      ${tot.mean():.1f}bn   (analytic: ${P.mean(0).sum()*el.sum():.1f}bn)")
    for q in (50,75,90,95,99): print(f"  {q}th percentile loss     ${np.percentile(tot,q):.1f}bn")
    print("  Expected loss by year  ", np.round(L.mean(0),2))
    one=L[war]; print(f"  Loss per war: min ${one.min():.1f}bn, 5th ${np.percentile(one,5):.1f}, median ${np.median(one):.1f}, 95th ${np.percentile(one,95):.1f}, max ${one.max():.1f}bn")
    np.save('sim_tot_nodef.npy',tot)
