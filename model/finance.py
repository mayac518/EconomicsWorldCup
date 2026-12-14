import numpy as np, pickle
from scipy.optimize import linprog
import optimiser as O
p=np.array([0.187,0.162,0.200,0.222,0.234])
B=pickle.load(open('best_plans.pkl','rb'))
def plan_items(key):
    s,l,t,acts,fac,upf=B[key]; O.UPF=1.0; pl=O.rebuild(p,acts,fac); return pl
def schedule(pl, oil=0.0):
    items=pl.items; nI=len(items)
    # variables: x_j (fraction paid upfront) for j, then c (annual ceiling)
    fixed=np.zeros(5); A=[]; up_rows=[]; inst_rows=[]; fee=[]
    for it in items:
        k=O.YEARS.index(it['year'])
        u=it.get('upfront',0); ox=it.get('opex',0)
        fixed[k:]+=ox
        if it['kind']=='western pass fortification':
            upv=np.zeros(5); upv[k]=3.0; inv=np.zeros(5); inv[k:k+3]=3.3/3
        else:
            upv=np.zeros(5); upv[k]=u; inv=np.zeros(5)
            if u>0: inv[k:]=u*1.1/(5-k)
        up_rows.append(upv); inst_rows.append(inv); fee.append(inv.sum()-upv.sum())
    U=np.array(up_rows).T; I=np.array(inst_rows).T     # 5 x nI
    # cash_t = fixed_t + I_t.(1-x) + U_t.x = fixed_t + I_t.1 + (U_t-I_t).x  <= c + oil
    Aub=np.hstack([U-I, -np.ones((5,1))]); bub=-(fixed+I.sum(1))+oil
    bounds=[(0,1)]*nI+[(0,None)]
    r1=linprog(np.r_[np.zeros(nI),1.0],A_ub=Aub,b_ub=bub,bounds=bounds,method='highs')
    cstar=r1.x[-1]
    bounds2=[(0,1)]*nI+[(cstar+1e-6,cstar+1e-6)]
    r2=linprog(np.r_[-np.array(fee),0.0],A_ub=Aub,b_ub=bub,bounds=bounds2,method='highs')  # minimise fees = sum fee_j*(1-x_j) -> maximise sum fee_j x_j
    x=r2.x[:nI]
    cash=fixed+I@(1-x)+U@x
    fees=float(np.dot(fee,1-x))
    return cstar,cash,fees
if __name__ == '__main__':
  for key,label in [(7.5,'$7.5bn plan'),(12.5,'$12.5bn plan'),('best','Best plan')]:
      pl=plan_items(key)
      c,cash,fees=schedule(pl)
      print(f"{label:14s} purchases+opex {pl.spend():5.2f}  instalment fees {fees:4.2f}  smallest even annual budget {c:4.2f}bn  cash by year {np.round(cash,2)}  5yr cash {cash.sum():.2f}")
      print(f"{'':14s} -> extra needed above $1.5bn/yr: {max(0,c-1.5):.2f}/yr  ({max(0,c-1.5)*5:.2f} over 5 yrs);  of which healthcare can cover up to 1.0/yr; oil would add 0.35/yr")
