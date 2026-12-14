import numpy as np, pickle, sys
import optimiser as O
p=np.array([0.187,0.162,0.200,0.222,0.234])
def cashflow(pl,upf):
    cf=np.zeros(5)
    for it in pl.items:
        k=O.YEARS.index(it['year'])
        up=it.get('upfront',0); ox=it.get('opex',0)
        if it['kind']=='diplomacy initiative': cf[k]+=1.0; continue
        if it['kind']=='western pass fortification':
            if upf>1: cf[k:k+3]+=3.3/3
            else: cf[k]+=3.0
            continue
        if upf>1: cf[k:]+=up*1.1/(5-k)
        else: cf[k]+=up
        cf[k:]+=ox
    return cf
def show(fname):
    name,cap,spend,loss,tot,acts,fac,upf=pickle.load(open(fname,'rb'))
    O.UPF=upf; pl=O.rebuild(p,acts,fac)
    print(f"\n=== {name}: spend {pl.spend():.2f}  expected loss {pl.exp_loss():.2f}  total {pl.total():.2f}")
    from collections import defaultdict
    g=defaultdict(list)
    for it in pl.items: g[it['kind']].append(it)
    for k,its in g.items():
        print(f"  {k:26s} x{len(its):2d}  ${sum(i['cost'] for i in its):5.2f}bn  years {sorted(set(i['year'] for i in its))}")
        for i in its: print(f"       - {i['where'][:80]}")
    print("  cash flow by year:", np.round(cashflow(pl,upf),2), " sum", round(cashflow(pl,upf).sum(),2))
    return pl
if __name__=='__main__':
    for f in sys.argv[1:]: show(f)
