"""
Centerland defence optimiser.

Objective (what the judges score): total risk-adjusted cost 2027-2031
    = everything we spend  +  expected economic damage from war.

Expected damage = sum over years t and regions i of
    P(war in t) x P(region i damaged | war) x value_i
with P(war) cut 15% in diplomacy years, P(damage) cut by the mountain-pass
fortification, the strongest aerial system covering i (+10pp under radar),
and a tank company (applied on top); site hardening halves value_i at risk.

Search: greedy marginal analysis (add the purchase with the largest
net saving = damage avoided - cost, repeat until nothing pays), then a
removal pass (drop anything that no longer pays its way), repeated.
Purchase year is part of each candidate.
"""
import pickle, numpy as np, itertools, json

MINK = 0    # earliest purchase-year index allowed (for escalation plans)
UPF = 1.0   # 1.1 when purchases are paid in instalments (10% fee)
YEARS = [2027, 2028, 2029, 2030, 2031]
NT = 5
PD = {'1': .10, '2': .15, '3': .25, '4': .40, '5': .80}

R = pickle.load(open('regions.pkl', 'rb'))
N = len(R)
NAME = [x['region'] for x in R]
V0 = np.array([x['value'] for x in R], float) / 1000.0           # $bn
D = np.array([PD[x['threat']] if x['threat'] in PD else 0 for x in R])
MT = np.array([x['mountain'] for x in R], bool)
TYPE = [x['type'] for x in R]
RIVER = np.array([t == 'W' for t in TYPE])
GRID = -np.ones((32, 17), int)                                    # [col,row] -> idx
for i, x in enumerate(R):
    GRID[x['col'], x['row']] = i
WEAK_MT = set()   # official planner data gives mountain flags directly
COLS = [chr(65 + i) for i in range(26)] + ['AA', 'AB', 'AC', 'AD', 'AE', 'AF']


from functools import lru_cache
@lru_cache(maxsize=None)
def _block(c0, r0, w, h):
    out = []
    for c in range(c0, c0 + w):
        for r in range(r0, r0 + h):
            if 0 <= c < 32 and 1 <= r <= 16 and GRID[c, r] >= 0:
                out.append(GRID[c, r])
    return np.array(out, int)
def block(c0, r0, w, h):
    return _block(c0, r0, w, h)
def _old_block(c0, r0, w, h):
    """indices of regions in block with top-left (col c0,row r0), size w x h"""
    out = []
    for c in range(c0, c0 + w):
        for r in range(r0, r0 + h):
            if 0 <= c < 32 and 1 <= r <= 16 and GRID[c, r] >= 0:
                out.append(GRID[c, r])
    return np.array(out, int)


def opex_years(k):            # purchased in year index k -> years of opex paid
    return NT - k


class Plan:
    def __init__(self, p_war, factory=True, factory_year=0):
        self.p = np.array(p_war, float)
        self.dip = np.zeros(NT, bool)
        self.fort = None                       # start year index
        self.V = V0.copy()
        self.H = np.ones((NT, N))              # hardening multiplier
        self.S = np.zeros((NT, N))             # strongest base aerial reduction
        self.Rd = np.zeros((NT, N), bool)      # radar cover
        self.M = np.ones((NT, N))              # tank multiplier
        self.items = []                        # list of dicts
        self.occ = {'tank': np.zeros(N, bool), 'battery': np.zeros(N, bool)}  # no same-type overlap
        self.runways = {}                      # key -> cells
        self.factory = factory
        self.factory_year = factory_year
        if factory:
            self.items.append(dict(kind='drone factory', year=YEARS[factory_year],
                                   where='S9-T9 (2 rural regions, 4 steps from Capital Airport)',
                                   cost=0.6*UPF, upfront=0.6, opex=0))

    # ---------- core quantities ----------
    def W(self):
        P = self.p * np.where(self.dip, 0.85, 1.0)
        F = np.ones(NT)
        if self.fort is not None:
            for t in range(NT):
                yrs = t - self.fort
                if yrs >= 0:
                    F[t] = 1 - [0.05, 0.10, 0.15][min(yrs, 2)]
        return (P * F)[:, None] * (self.V * D)[None, :]

    def A(self, S=None, Rd=None):
        S = self.S if S is None else S
        Rd = self.Rd if Rd is None else Rd
        return S + 0.10 * (S > 0) * Rd

    def contrib(self):
        return self.W() * self.H * (1 - self.A()) * self.M

    def exp_loss(self):
        return self.contrib().sum()

    def spend(self):
        return sum(it['cost'] for it in self.items)

    def total(self):
        return self.exp_loss() + self.spend()


# ------------------------------------------------------------------
# candidate generators: each returns (net_saving, cost, apply_fn, description)
# ------------------------------------------------------------------
def cand_battery(pl, C, Wb):
    out = []
    A = pl.A()
    for c0 in range(-1, 31):
        for r0 in range(0, 16):
            idx = block(c0, r0, 3, 3)
            if len(idx) == 0:
                continue
            ctr = GRID[c0 + 1, r0 + 1] if 0 <= c0 + 1 < 32 and 1 <= r0 + 1 <= 16 else -1
            if ctr < 0:
                continue                         # centre must be inside Centerland
            if pl.occ['battery'][idx].any():
                continue
            for k in range(MINK, NT):
                S2 = np.maximum(pl.S[k:, idx], 0.40)
                A2 = S2 + 0.1 * pl.Rd[k:, idx]
                new = Wb[k:, idx] * (1 - A2)
                ben = C[k:, idx].sum() - new.sum()
                cost = 0.4*UPF + 0.05 * opex_years(k)
                if ben - cost > 1e-9:
                    out.append((ben - cost, cost, ('battery', c0, r0, k)))
    return out


def cand_tank(pl, C):
    out = []
    for c0 in range(-1, 32):
        for r0 in range(0, 17):
            full = block(c0, r0, 2, 2)
            if len(full) == 0 or pl.occ['tank'][full].any():
                continue
            idx = full[~MT[full] & ~RIVER[full]]
            if len(idx) == 0:
                continue
            for k in range(MINK, NT):
                m = pl.M[k:, idx]
                gain = C[k:, idx] * np.where(m == 1, 0.35, 0.0)
                ben = gain.sum()
                cost = 0.3*UPF + 0.02 * opex_years(k)
                if ben - cost > 1e-9:
                    out.append((ben - cost, cost, ('tank', c0, r0, k)))
    return out


def cand_harden(pl, C):
    out = []
    for i in range(N):
        if pl.H[-1, i] < 1 or pl.V[i] == 0:
            continue
        for k in range(MINK, NT):
            ben = 0.5 * C[k:, i].sum()
            if ben - 0.3*UPF > 1e-9:
                out.append((ben - 0.3*UPF, 0.3*UPF, ('harden', i, k)))
    return out


def cand_drone(pl, C, Wb):
    if not pl.factory:
        return []
    k0 = max(pl.factory_year + 2, MINK)
    out = []
    for i in range(N):
        if pl.V[i] == 0:
            continue
        S2 = np.maximum(pl.S[k0:, i], 0.30)
        A2 = S2 + 0.1 * pl.Rd[k0:, i]
        ben = C[k0:, i].sum() - (Wb[k0:, i] * (1 - A2)).sum()
        if ben - 0.02*UPF > 1e-9:
            out.append((ben - 0.02*UPF, 0.02*UPF, ('drone', i, k0)))
    return out


def cand_radar(pl, C, Wb):
    out = []
    for i in np.where(MT)[0]:
        if NAME[i] in WEAK_MT:
            continue                   # only faint contour at the cell edge: don't rely on it for siting
        c, r = R[i]['col'], R[i]['row']
        idx = block(c - 3, r - 3, 7, 7)
        for k in range(MINK, NT):
            Rd2 = np.ones_like(pl.Rd[k:, idx])
            A2 = pl.S[k:, idx] + 0.1 * (pl.S[k:, idx] > 0)
            new = Wb[k:, idx] * (1 - A2)
            ben = C[k:, idx].sum() - new.sum()
            cost = 0.3*UPF + 0.05 * opex_years(k)
            if ben - cost > 1e-9:
                out.append((ben - cost, cost, ('radar', int(i), k)))
    return out


def runway_options():
    """All straight 3-region runways on land; existing airports."""
    opts = []
    cap = [GRID[20, 9], GRID[21, 9], GRID[22, 9]]                # U9 V9 W9
    opts.append(('Capital Airport U9-W9', cap, 0.0, []))
    for ext in ([GRID[18, 3]], [GRID[21, 3]]):                    # S3 or V3
        cells = sorted([GRID[19, 3], GRID[20, 3]] + ext, key=lambda j: R[j]['col'])
        new = ext
        cost = sum(1.0 * (1.4 if MT[j] else 1.0) for j in new)
        opts.append((f"Northern Airstrip extended to {NAME[ext[0]]}", cells, cost, new))
    bad = set(['W', 'S', 'B', 'A', 'K'])                         # no runways on water/bridges/capital
    for c in range(32):
        for r in range(1, 17):
            for dc, dr in ((1, 0), (0, 1)):
                cells = [GRID[c + dc * s, r + dr * s] if (c + dc * s < 32 and r + dr * s <= 16) else -1 for s in range(3)]
                if min(cells) < 0 or any(TYPE[j] in bad or V0[j] > 1.2 for j in cells):
                    continue
                cost = sum(1.0 * (1.4 if MT[j] else 1.0) for j in cells)
                opts.append((f"New runway {NAME[cells[0]]}-{NAME[cells[2]]}", cells, cost, cells))
    return opts


RUNWAYS = runway_options()


def cand_jets(pl, C, Wb):
    out = []
    Wunit = pl.W() / np.where(pl.V > 0, pl.V, 1)[None, :]
    Wunit[:, pl.V == 0] = (pl.W()[:, pl.V == 0]*0 + (pl.p*np.where(pl.dip,.85,1))[:,None]*D[pl.V==0][None,:])
    for ri, (rname, cells, rcost, newcells) in enumerate(RUNWAYS):
        built = rname in pl.runways
        cs = [R[j]['col'] for j in cells]; rs = [R[j]['row'] for j in cells]
        # block top-left so that runway sits in central 4x4 (offsets 3..6)
        for c0 in range(max(cs) - 6, min(cs) - 3 + 1):
            for r0 in range(max(rs) - 6, min(rs) - 3 + 1):
                idx = block(c0, r0 - 0, 10, 10) if False else block(c0, r0, 10, 10)
                for k in range(MINK, min(NT, MINK + 3)):
                    # runway conversion raises value of new cells to airport ($1.2bn)
                    dV = np.zeros(N)
                    if not built:
                        for j in newcells:
                            dV[j] = max(0, 1.2 - pl.V[j]) if pl.V[j] < 1.2 else 0
                            if pl.V[j] > 1.2:
                                dV[j] = 1.2 - pl.V[j]
                    S2 = np.maximum(pl.S[k:, idx], 0.50)
                    A2 = S2 + 0.1 * pl.Rd[k:, idx]
                    new = Wb[k:, idx] * (1 - A2)
                    ben = C[k:, idx].sum() - new.sum()
                    if dV.any():                      # extra exposure from converted cells (all years)
                        Wb_cells = Wunit
                        j = np.where(dV != 0)[0]
                        S3 = pl.S.copy(); S3[k:, idx] = np.maximum(S3[k:, idx], 0.5)
                        A3 = S3 + 0.1 * (S3 > 0) * pl.Rd
                        ben -= (Wb_cells[:, j] * dV[j] * pl.H[:, j] * (1 - A3[:, j]) * pl.M[:, j]).sum()
                    cost = (1.5 + (0 if built else rcost))*UPF + 0.3 * opex_years(k)
                    if ben - cost > 1e-9:
                        out.append((ben - cost, cost, ('jet', ri, c0, r0, k)))
    return out


def cand_policy(pl, C):
    out = []
    for t in range(MINK, NT):
        if not pl.dip[t]:
            ben = 0.15 * C[t].sum()
            if ben - 1.0 > 1e-9:
                out.append((ben - 1.0, 1.0, ('dip', t)))
    if pl.fort is None:
        for k in range(MINK, NT):
            F = np.ones(NT)
            for t in range(k, NT):
                F[t] = 1 - [0.05, 0.10, 0.15][min(t - k, 2)]
            ben = ((1 - F)[:, None] * C).sum()
            # cost: $3.0bn paid upfront (instalment option adds $0.3bn; used only for cash-flow)
            if ben - 3.0*UPF > 1e-9:
                out.append((ben - 3.0*UPF, 3.0*UPF, ('fort', k)))
    return out


# ------------------------------------------------------------------
def apply(pl, act):
    kind = act[0]
    if kind == 'battery':
        _, c0, r0, k = act
        idx = block(c0, r0, 3, 3)
        pl.occ['battery'][idx] = True
        pl.S[k:, idx] = np.maximum(pl.S[k:, idx], 0.40)
        pl.items.append(dict(kind='air-defence battery', year=YEARS[k],
                             where=f"3x3 centred on {COLS[c0+1]}{r0+1}", cost=0.4*UPF + 0.05 * opex_years(k),
                             upfront=0.4, opex=0.05, act=act))
    elif kind == 'tank':
        _, c0, r0, k = act
        idx = block(c0, r0, 2, 2); pl.occ['tank'][idx] = True; idx = idx[~MT[idx] & ~RIVER[idx]]
        pl.M[k:, idx] = 0.65
        pl.items.append(dict(kind='tank company', year=YEARS[k],
                             where=f"2x2 from {COLS[max(c0,0)]}{max(r0,1)} ({', '.join(NAME[j] for j in idx)})",
                             cost=0.3*UPF + 0.02 * opex_years(k), upfront=0.3, opex=0.02, act=act))
    elif kind == 'harden':
        _, i, k = act
        pl.H[k:, i] = 0.5
        pl.items.append(dict(kind='site hardening', year=YEARS[k], where=NAME[i], cost=0.3*UPF, upfront=0.3, opex=0, act=act))
    elif kind == 'drone':
        _, i, k = act
        pl.S[k:, i] = np.maximum(pl.S[k:, i], 0.30)
        pl.items.append(dict(kind='interceptor drone', year=YEARS[k], where=NAME[i], cost=0.02*UPF, upfront=0.02, opex=0, act=act))
    elif kind == 'radar':
        _, i, k = act
        c, r = R[i]['col'], R[i]['row']
        idx = block(c - 3, r - 3, 7, 7)
        pl.Rd[k:, idx] = True
        pl.items.append(dict(kind='radar network', year=YEARS[k], where=f"{NAME[i]} (7x7)", cost=0.3*UPF + 0.05 * opex_years(k),
                             upfront=0.3, opex=0.05, act=act))
    elif kind == 'jet':
        _, ri, c0, r0, k = act
        rname, cells, rcost, newcells = RUNWAYS[ri]
        built = rname in pl.runways
        if not built:
            pl.runways[rname] = cells
            for j in newcells:
                pl.V[j] = 1.2
            if rcost > 0:
                pl.items.append(dict(kind='runway construction', year=YEARS[k], where=rname, cost=rcost*UPF, upfront=rcost, opex=0, act=act))
        idx = block(c0, r0, 10, 10)
        pl.S[k:, idx] = np.maximum(pl.S[k:, idx], 0.50)
        pl.items.append(dict(kind='fighter jet squadron', year=YEARS[k],
                             where=f"{rname}; covers {COLS[max(c0,0)]}{max(r0,1)}-{COLS[min(c0+9,31)]}{min(r0+9,16)}",
                             cost=1.5*UPF + 0.3 * opex_years(k), upfront=1.5, opex=0.3, act=act))
    elif kind == 'dip':
        pl.dip[act[1]] = True
        pl.items.append(dict(kind='diplomacy initiative', year=YEARS[act[1]], where='national', cost=1.0, upfront=0, opex=1.0, act=act))
    elif kind == 'fort':
        pl.fort = act[1]
        pl.items.append(dict(kind='western pass fortification', year=YEARS[act[1]], where='B10-D10', cost=3.0*UPF, upfront=3.0, opex=0, act=act))


def rebuild(p_war, acts, factory):
    pl = Plan(p_war, factory=factory)
    # runways/jets must precede others for value changes; order preserved otherwise
    for a in acts:
        apply(pl, a)
    return pl


def fin_cost(item_cost, act, cap):
    return item_cost

def optimise(p_war, factory=True, verbose=False, use=('battery', 'tank', 'harden', 'drone', 'radar', 'jet', 'policy'), cap=None, start=(), lock=False):
    locked = set(start) if lock else set()
    pl = Plan(p_war, factory=factory)
    acts = []
    for a in start:
        acts.append(a); apply(pl, a)
    for outer in range(10):
        # ---- add phase
        while True:
            C = pl.contrib()
            Wb = pl.W() * pl.H * pl.M             # damage weight before aerial reduction
            cands = []
            if 'policy' in use: cands += cand_policy(pl, C)
            if 'jet' in use: cands += cand_jets(pl, C, Wb)
            if 'battery' in use: cands += cand_battery(pl, C, Wb)
            if 'tank' in use: cands += cand_tank(pl, C)
            if 'harden' in use: cands += cand_harden(pl, C)
            if 'drone' in use: cands += cand_drone(pl, C, Wb)
            if 'radar' in use: cands += cand_radar(pl, C, Wb)
            if cap is not None:
                room = cap - pl.spend()
                cands = [c for c in cands if c[1] <= room + 1e-9]
            if not cands:
                break
            if cap is None:
                best = max(cands, key=lambda z: z[0])
            else:
                best = max(cands, key=lambda z: (z[0] + z[1]) / z[1])   # best saving per $
            acts.append(best[2]); apply(pl, best[2])
            if verbose:
                print(f"  + {pl.items[-1]['kind']:24s} {pl.items[-1]['where'][:60]:60s} net saving {best[0]:6.2f}  total {pl.total():7.2f}")
        # ---- removal phase
        changed = False
        base = pl.total()
        for a in list(acts):
            if a in locked:
                continue
            trial = [x for x in acts if x != a]
            t2 = rebuild(p_war, trial, factory)
            if t2.total() < base - 1e-6:
                acts = trial; pl = t2; base = pl.total(); changed = True
                if verbose: print(f"  - removed {a}  total {base:7.2f}")
        if not changed:
            break
    # drop factory if no drones bought
    if factory and not any(a[0] == 'drone' for a in acts):
        pl = rebuild(p_war, acts, False)
    return pl, acts


if __name__ == '__main__':
    p = np.array([0.187, 0.162, 0.200, 0.222, 0.234])
    none = Plan(p, factory=False)
    print(f"No defence: expected loss {none.exp_loss():.2f}bn")
    for fac in (True, False):
        pl, acts = optimise(p, factory=fac, verbose=False)
        print(f"\nfactory={fac}: spend {pl.spend():.2f}  exp loss {pl.exp_loss():.2f}  TOTAL {pl.total():.2f}  items {len(pl.items)}")
        pickle.dump((acts, fac), open(f'best_fac{int(fac)}.pkl', 'wb'))
