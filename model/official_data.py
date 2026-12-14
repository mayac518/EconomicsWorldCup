"""Step 1 (final): build the region table from the official Centerland planner.

official.json holds Type, Value, Threat and Mountainous for every one of the 334
regions, read from the organisers' planner (economicsworldcup.org/planner-centerland)
by hovering each grid square. It replaces our own map reading (threat.py,
build_regions.py, corrections.py), which we keep for comparison: it matched the
official data on 320 of our 321 regions but missed 14 small border slivers.
"""
import json, pickle, csv

COLS = [chr(65 + i) for i in range(26)] + ['AA', 'AB', 'AC', 'AD', 'AE', 'AF']
TYPE = {'Capital': 'K', 'Industrial': 'I', 'Bridge': 'B', 'City': 'C', 'Reservoir': 'S',
        'Airport': 'A', 'Rural': 'R', 'Forest': 'F', 'Mountain': 'M', 'River': 'W'}
THREAT = {'10%': '1', '15%': '2', '25%': '3', '40%': '4', '80%': '5', '0%': 'w'}

rows = []
for k, (t, v, th, m) in json.load(open('official.json')).items():
    col = ''.join(ch for ch in k if ch.isalpha()); row = int(''.join(ch for ch in k if ch.isdigit()))
    rows.append(dict(region=k, col=COLS.index(col), row=row, type=TYPE[t.split(',')[0]],
                     name=t.split(', ')[1] if ', ' in t else '',
                     value=int(v.replace('$', '').replace('m', '').replace(',', '')),
                     mountain=int(m == 'Yes'), threat=THREAT[th]))
rows.sort(key=lambda x: (x['row'], x['col']))
pickle.dump(rows, open('regions.pkl', 'wb'))
with open('regions.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
print(len(rows), 'regions, total value $%.1fbn' % (sum(r['value'] for r in rows) / 1000))
