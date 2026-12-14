import numpy as np
from scipy.optimize import least_squares
from war_model import curve, state_probs, simulate, EXPERTS, YEARS

W = np.array([[3,2,1,1,1],[2,2,2,2,2],[1,1,3,3,3]],float)
data = np.array(list(EXPERTS.values()))/100
def run(h_C):
    # free: h_T, pi0, a, j1, j2 ; h_T forced above h_C
    def full(x): return [h_C, x[0], x[1], x[2], x[3], x[4]]
    def resid(x):
        c,_=curve(full(x)); return (np.sqrt(W)*(data-c)).ravel()
    rng=np.random.default_rng(0); best=None
    for _ in range(300):
        r=least_squares(resid, rng.uniform([h_C+.01,0,0,0,0],[0.9,1,1,.2,1]),
                        bounds=([h_C+.01,0,0,0,0],[1,1,1,.2,1]))
        if best is None or r.cost<best.cost: best=r
    return np.array(full(best.x)), best
for hc in (0.05,0.07,0.10):
    p,r=run(hc); c,_=curve(p); paths=simulate(p); ry=paths.sum(1)
    print(f"\nh_C={hc}: h_T={p[1]:.3f} pi0={p[2]:.2f} a={p[3]:.2f} j1={p[4]:.3f} j2={p[5]:.2f}  wRMSE={np.sqrt(2*r.cost/W.sum())*100:.1f}pp")
    print("  P(war):", np.round(c*100,1), " P(tense):", np.round(state_probs(p)*100,0))
    print("  war-years p10/p50/p90/mean:", [round(np.percentile(ry,q),2) for q in (10,50,90)], round(ry.mean(),2),
          " P(any war):", f"{1-np.prod(1-c):.0%}")
    np.save(f"params_h{int(hc*100)}.npy",p)
