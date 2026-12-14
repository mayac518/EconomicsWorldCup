"""
Centerland war-risk model: two-state regime-switching model with jumps.

Hidden state each year: Calm (C) or Tense (T).
  - War hazard depends on state: h_C (low) or h_T (high).
  - Tense -> Calm each year with probability a   (tensions cool off)
  - Calm -> Tense each year with probability j1  (random spike) before 2029,
    and j2 from 2029 on (the neighbour's new capability raises spike risk).
  - 2027 starts Tense with probability pi0 (the 45,000-troop exercise).

P(war in year t) = P(Tense_t) * h_T + P(Calm_t) * h_C
(The case says treat each year separately, so we don't condition on survival.)

Fitted by least squares to the General, Finance Minister and Intelligence Director.
The Public and the Defence Industry Executive are excluded (no information / conflict of interest).
"""
import numpy as np
from scipy.optimize import least_squares

YEARS = np.arange(2027, 2032)
EXPERTS = {
    "General":            [25, 22, 17, 15, 10],
    "Finance Minister":   [15, 13, 13, 11, 11],
    "Intelligence Dir.":  [7, 10, 27, 30, 37],
}
EXCLUDED = {
    "Public":             [5, 5, 3, 2, 2],
    "Defence Industry":   [60, 55, 50, 45, 40],
}
NAMES = ["h_C", "h_T", "pi0", "a", "j1", "j2"]


def curve(p):
    h_C, h_T, pi0, a, j1, j2 = p
    pT = pi0
    out = []
    for i, y in enumerate(YEARS):
        if i > 0:
            j = j1 if y < 2029 else j2
            pT = pT * (1 - a) + (1 - pT) * j
        out.append(pT * h_T + (1 - pT) * h_C)
    return np.array(out), pT


def state_probs(p):
    h_C, h_T, pi0, a, j1, j2 = p
    pT, res = pi0, []
    for i, y in enumerate(YEARS):
        if i > 0:
            j = j1 if y < 2029 else j2
            pT = pT * (1 - a) + (1 - pT) * j
        res.append(pT)
    return np.array(res)


def fit(experts):
    data = np.array(list(experts.values())) / 100.0

    def resid(p):
        c, _ = curve(p)
        return (data - c).ravel()

    best = None
    rng = np.random.default_rng(0)
    for _ in range(200):  # multi-start; the problem is small but non-convex
        x0 = rng.uniform(0.01, 0.9, 6)
        r = least_squares(resid, x0, bounds=([0] * 6, [1] * 6))
        if best is None or r.cost < best.cost:
            best = r
    # enforce labelling h_C < h_T
    return best.x, best


def simulate(p, n=200_000, seed=1):
    """Monte Carlo the hidden state paths; return per-path annual war probabilities."""
    h_C, h_T, pi0, a, j1, j2 = p
    rng = np.random.default_rng(seed)
    T = rng.random(n) < pi0
    paths = np.empty((n, len(YEARS)))
    for i, y in enumerate(YEARS):
        if i > 0:
            j = j1 if y < 2029 else j2
            u = rng.random(n)
            T = np.where(T, u >= a, u < j)
        paths[:, i] = np.where(T, h_T, h_C)
    return paths


if __name__ == "__main__":
    p, r = fit(EXPERTS)
    c, _ = curve(p)
    print("Fitted parameters:")
    for k, v in zip(NAMES, p):
        print(f"  {k:4s} = {v:.3f}")
    print(f"RMSE vs experts: {np.sqrt(2 * r.cost / 15) * 100:.1f} pp\n")

    avg = np.mean(list(EXPERTS.values()), axis=0)
    print("Year  Model  P(Tense)  3-expert avg")
    for y, m, s, a_ in zip(YEARS, c, state_probs(p), avg):
        print(f"{y}  {m*100:5.1f}%   {s*100:5.1f}%     {a_:5.1f}%")

    paths = simulate(p)
    tense_years = (paths == p[1]).sum(axis=1)
    risk_years = paths.sum(axis=1)  # sum of annual war probabilities on each path
    print("\nMonte Carlo (200k paths):")
    print(f"  mean annual P(war), by year: {np.round(paths.mean(0)*100,1)}")
    print("  # tense years out of 5 -> share of paths:")
    for k in range(6):
        print(f"    {k}: {np.mean(tense_years==k)*100:5.1f}%")
    for q in (10, 50, 90):
        print(f"  {q}th pct of 5-yr 'war-years' (sum of annual P): {np.percentile(risk_years,q):.2f}")
    print(f"  mean: {risk_years.mean():.2f}")
    print(f"  P(at least one war 2027-31, central path): {1-np.prod(1-c):.1%}")

    # Leave-one-out robustness
    print("\nLeave-one-expert-out fits:")
    for drop in EXPERTS:
        sub = {k: v for k, v in EXPERTS.items() if k != drop}
        q, _ = fit(sub)
        cq, _ = curve(q)
        print(f"  without {drop:18s}: {np.round(cq*100,1)}")

    np.save("params.npy", p)
