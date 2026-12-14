# Centerland National Defence Strategy 2027–2031

Economics World Cup 2026 · Team: Spain World Cup Winners 2026 – CLSG

This repository holds the model behind our submission. It answers one question: how should Centerland spend on defence between 2027 and 2031 to minimise the **total risk-adjusted cost**, meaning everything it spends plus the expected economic damage from war?

**Our recommendation: commit what we can defend today, escalate on warning.**
Commit a $7.15bn core plan inside the $1.5bn-a-year defence budget, and release up to $1bn a year of healthcare money only if agreed warning signs appear. Expected total cost falls from $75.5bn (no defence) to $49.3bn, the same as committing all the healthcare money upfront, while using only half of it on average.

## Results

All figures are $bn over 2027–2031. Expected values are exact, computed over all 32 possible Calm/Tense paths.

| Plan | Spend | Expected war damage | Expected total |
| --- | --- | --- | --- |
| No defence | 0.0 | 75.5 | 75.5 |
| Plan 1: core only, within $1.5bn a year | 7.1 | 45.7 | 52.9 |
| Plan 2: core plus all healthcare money now | 12.2 | 37.1 | 49.3 |
| Plan 3: maximum value | 18.0 | 29.8 | 47.8 |
| **Escalate on warning (recommended)** | **9.7 (average)** | **39.6** | **49.3** |

## How the model works

Four linked models, each feeding the next:

1. **War-risk model.** Each year Centerland is Calm (7% chance of war) or Tense (42%), and can jump between the two. The model is fitted to three stakeholders (the General, the Finance Minister, the Intelligence Director), each weighted where their expertise applies. Forecast: 18.7%, 16.2%, 20.0%, 22.2%, 23.4% for 2027–2031.
2. **War-damage model.** 334 regions with their value, threat zone and mountain terrain, taken from the organisers' official Centerland planner. Our own cell-by-cell reading of the case maps matched it on 320 of our 321 regions; we now use the official data. One war destroys $75.3bn in expectation.
3. **Defence optimiser.** Applies every procurement rule in the case (coverage areas, runways, radar sites, stacking limits, purchase years, instalments) and searches for the plan with the lowest total cost at each budget.
4. **Simulation and stress tests.** 200,000 simulated five-year futures compare plans in each kind of future (no war, one war, several wars), and the plans are re-tested with war risk scaled from 5% to 40% a year.

## Running it

Python 3 with numpy, scipy and Pillow (`pip install -r requirements.txt`). Run every script from inside `model/`. The saved data files mean you can start at any step; running from step 1 rebuilds everything. Simulations use fixed random seeds, so every figure repeats exactly.

| Step | Script | What it does | Writes |
| --- | --- | --- | --- |
| 1 | `official_data.py` | Build the region table from the official planner data (`official.json`) | `regions.pkl`, `regions.csv` |
| 2 | `anchored.py` | Fit the Calm/Tense war-risk model | `params_h7.npy` |
| 3 | `wargame.py` | War damage with no defence | printed report |
| 4 | `pipeline.py`, then `core.py` | Best plan at each budget, then the core plan that fits $1.5bn in every year (slow: about 20 minutes) | `best_plans.pkl` |
| 5 | `esc_v3.py` | Upgrade plan for each possible warning year, within $1bn a year | `escalation_plans_v2.pkl` |
| 6 | `esc_v2_numbers.py` | Exact expected values, the 200,000-future simulation and stress tests | `v2_numbers.pkl`, printed tables |
| 7 | `finance.py` | Payment schedules by linear programme | printed tables |
| 8 | `draw_plan.py`, `draw_escalation.py` | Plan maps | `outputs/*.png` |

Our original map-reading scripts (`grid.py`, `classify.py`, `threat.py`, `build_regions.py`, `corrections.py`) are kept for comparison; `threat.py` and `build_regions.py` need the case map images in `model/pages/`. Supporting modules: `war_model.py` (Calm/Tense model and simulation), `optimiser.py` (cost rules and search), `exact.py` (exact path enumeration), `show.py` (prints a plan's contents).

## Key assumptions

- Each year's war is separate and damage recurs in each war, as the case instructs.
- Regions are damaged independently once war starts.
- No interest rate or discounting, so buying early costs nothing extra.
- No two units of the same type cover the same region.
- A warning sign reveals a Tense year at the start of that year.
- Adversary adaptation is not modelled: the case fixes each region's damage risk.
- The optimiser is a strong heuristic, not a proof of the best possible plan.

## Note on case materials

`model/pages/` contains the two map images from the Economics World Cup 2026 case study, and the plan maps in `outputs/` are drawn on top of them. They are © Economics World Cup and are included only so the private repository can reproduce our results. Remove them, or check with the organisers, before making this repository public.
