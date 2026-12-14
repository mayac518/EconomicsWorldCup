"""Step 4b: the core plan (Plan 1) = the best plan that keeps cash within $1.5bn in EVERY year.

Searches with a five-year cap just under $7.5bn (instalment pricing) and keeps the first
plan whose fee-minimising payment schedule fits $1.5bn a year. Adds B['core'] to best_plans.pkl.
"""
import numpy as np, pickle
import optimiser as O, pipeline as PP
from finance import schedule

p = np.array([0.187, 0.162, 0.200, 0.222, 0.234])
B = pickle.load(open('best_plans.pkl', 'rb'))
for cap in (7.4, 7.3, 7.2, 7.1, 7.0):
    pl, acts, fac = PP.search(cap, 1.1, combos=False)
    O.UPF = 1.0
    pl1 = O.rebuild(p, acts, fac)
    c, cash, fees = schedule(pl1)
    print(f'cap {cap}: spend {pl1.spend():.2f} + fees {fees:.2f}, peak year {c:.3f}', np.round(cash, 2))
    if c <= 1.5 + 1e-6:
        B['core'] = (pl1.spend(), pl1.exp_loss(), pl1.exp_loss() + pl1.spend() + fees, acts, fac, 1.0)
        pickle.dump(B, open('best_plans.pkl', 'wb'))
        print('core plan saved')
        break
