"""Read version_comparison.py and fixed replay outputs; check matches and show counts."""
from pathlib import Path
import math
import csv
import sys
from collections import Counter
from statistics import mean

ROOT = Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent

def read(key):
    with (ROOT/("v11_"+key+".csv")).open() as f:
        return list(csv.DictReader(f))

rows = read("comparison")
extra = read("assists")
assert len(rows)==2240 and len(extra)==640
pairs={}
for r in rows+extra:
    k=tuple(r[x] for x in "cm way angle layout condition".split())
    v=pairs.setdefault(k,{})
    assert r['mode'] not in v
    v[r['mode']]=r
assert len(pairs)==560
for k,v in pairs.items():
    assert len(v)==(8 if k[0] in ('7','13') and abs(int(k[2]))<90 else 4)
    for field in ("bundle_sha","scene_sha","seed"):
        assert len({r[field] for r in v.values()})==1

def score(data):
    n=Counter(r['status'] for r in data)
    return (len(data),sum(math.isfinite(float(r["last_s"])) for r in data),
            *[n[x] for x in ("success","unstable_landing","fall","timeout","left_staircase","lost_map")],
            round(mean(float(r["roll_deg"]) for r in data),2),
            sum(abs(float(r["impulse_Ns"]))>0 for r in data))

print("n, reached, success, unstable, fall, timeout, left, lost, roll, pushed")
for mode in ("legacy","control","v11","experimental","heading","speed","both","tuned"):
    d=[v[mode] for v in pairs.values() if mode in v]
    if len(d)==560:
        print(mode,score(d))
    subset=[v[mode] for v in pairs.values() if len(v)==8]
    print("assist",mode,score(subset))
for k in ("cm","condition","angle"):
    for val in sorted({r[k] for r in rows}):
        for w in (["up","down"] if k=="cm" else ["all"]):
            groups=[[r for r in rows if r[k]==val and (w=="all" or r["way"]==w) and r["mode"]==mode] for mode in ("legacy","v11","experimental")]
            print(k,val,w,*[score(g)[:5] for g in groups])
for m1,m2 in [("legacy","v11"),("control","v11"),("v11","experimental")]:
    print(m1,m2,Counter((v[m1]["status"]=="success",v[m2]["status"]=="success") for v in pairs.values()))
for m in ("legacy","old","new"):
    d=[r for r in read("paths") if r["mode"]==m]
    s=lambda k:sum(float(r[k]) for r in d)
    print("paths",m,s("abs_m")/s("points")*1000,s("flicker_m")/s("pairs")*1000,s("edge_abs_m")/s("hits")*1000,s("hits")/(s("hits")+s("miss")),s("extra"),s("miss"),s("rejected"))
for m in ("original","direct"):
    for scenario in ("idle","walk","hold","brake","noise","left","right"):
        d=[r for r in read("flat") if r["mode"]==m and r["scenario"]==scenario]
        print("flat",m,scenario,len(d),*[round(mean(expr(r) for r in d),5) for expr in [
            lambda r:math.hypot(float(r['x_m']),float(r['y_m'])),lambda r:abs(float(r['y_m'])),
            lambda r:float(r['stop_drift_m'] or 0),lambda r:float(r['roll_rms_deg']),
            lambda r:float(r['roll_max_deg']),lambda r:float(r['target_diff2_rms'])]])
