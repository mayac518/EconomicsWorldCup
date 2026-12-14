"""Step 1b: manual corrections to the region table after build_regions.py.

- L3 and N3 (reservoir) and Z7 (river label) were flagged mountainous only because of
  icons/labels; they have no contour lines.
- V10 is a sliver under the 'Capital Airport' label: rural, not industrial.
- Replace the classifier's 'fill' column with share_inside: the share of each square
  inside the national border (border line counted as half).
"""
import pickle, csv
from grid import load, cell, is_border

R = pickle.load(open('regions.pkl', 'rb'))
im, a = load('pages/m15-002.png')
for x in R:
    if x['region'] in ('L3', 'N3', 'Z7'):
        x['mountain'] = 0
    if x['region'] == 'V10':
        x['type'], x['value'] = 'R', 200
    px, al = cell(im, a, x['col'], x['row'], inset=0)
    outside = (al == 0) | (px.max(1) <= 30)
    border = is_border(px) & ~outside
    land = (~outside) & ~border
    x['share_inside'] = round(float(min(1, (land.sum() + 0.5 * border.sum()) / len(px))), 3)
    x.pop('fill', None)
pickle.dump(R, open('regions.pkl', 'wb'))
with open('regions.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=R[0].keys()); w.writeheader(); w.writerows(R)
print(len(R), 'regions written to regions.csv')
