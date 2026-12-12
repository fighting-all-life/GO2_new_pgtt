"""Paired comparison. Resample whole layouts; trials on a layout are correlated."""
import csv
import sys
from collections import Counter
from pathlib import Path
import numpy as np

data = {}
source = Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).parent/'held_out.csv'
for row in csv.DictReader(source.open()):
    key=tuple(row[k] for k in 'layout cm way angle condition'.split())
    mode=row['mode']
    run=data.setdefault(key,{})
    assert mode not in run
    run[mode]=row
assert len(data)==480
for run in data.values():
    assert set(run)=={'old','new'}
    for key in ('config_sha','scene_sha'):
        assert run['old'][key]==run['new'][key]
def difference(run):
    return int(run['new']['status']=='success')-int(run['old']['status']=='success')
print('paired outcomes (+1 = new win):',Counter(map(difference,data.values())))
diff=np.array([np.mean([difference(r) for k,r in data.items() if k[0]==str(j)]) for j in range(81,91)])
rng=np.random.default_rng(20261212)
print('percentage points, 95% layout bootstrap',100*diff.mean(),100*np.percentile(
    rng.choice(diff,(20000,len(diff))).mean(axis=1),[2.5,97.5]))
for mode in ('old','new'):
    rows=[r[mode] for r in data.values()]
    print(mode, Counter(r['status'] for r in rows))
    print('lost updates, scans:',sum(int(r['rejected']) for r in rows),sum(int(r['observed']) for r in rows))
    print('mean roll peak, contact ticks:',[np.mean([float(r[k]) for r in rows]) for k in ('peak_roll_deg','collision_ticks')])
    for key in ('7up','7down','13up','13down','clean','noise','push','slip','0','20','-20'):
        sub=[r for r in rows if key in (r['cm']+r['way'],r['condition'],r['angle'])]
        print(key,sum(r['status']=='success' for r in sub),'/',len(sub), 'immediate instability:',
              sum(r['status']=='unstable_landing' and r['last_s']==r['end_s'] for r in sub))
