"""Fixed paths shared by both mappers. Compare relative height, edge, flicker and missing frames."""
from itertools import product
from pathlib import Path
import csv
import tempfile
import sys
import numpy as np
import compare
from compare import Scanner, sim


def run(mode, cm, way, layout, deg):
    rng = np.random.default_rng(layout)
    edge,tread = rng.uniform(.85,1.15),rng.uniform(.28,.40)
    heights = np.arange(7) * cm/100
    if way=="down":
        heights=heights[::-1]
    scanner=Scanner("old" if mode=="legacy" else mode, layout+700*cm+1000*deg+40000,
                    True, radius=.50 if mode=="legacy" else compare.RADIUS)
    yaw=np.deg2rad(deg)
    prev=None
    mae,edges,miss,false,flicker=[],[],0,0,[]
    for i in range(175):
        scanner.t=5*i
        xy=np.array([.02*i,.01*np.sin(i/8)])
        ref=sim.stair_scan(xy,yaw,edge,tread,heights)
        obs=scanner.acquire(xy,yaw,edge,tread,heights)
        if obs is None:
            prev=None
            continue
        # Compare both heights wrt their centre (constant world offset cancels).
        err=(obs-obs[5,4])-(ref-ref[5,4])
        mae.extend(abs(err.ravel()))
        if prev is not None:
            same=(prev[0]==ref)&(prev[0][5,4]==ref[5,4])
            flicker.extend(abs(err-prev[1])[same])
        prev=ref,err
        # Signed adjacent-height threshold, nearest match within each column.
        sign=1 if way=="up" else -1
        for truth,measured in zip((sign*(ref[:-1]-ref[1:])).T,(sign*(obs[:-1]-obs[1:])).T):
            found=list(np.flatnonzero(measured>cm/200))
            for target in np.flatnonzero(truth>cm/200):
                if not found or min(abs(j-target) for j in found)>1:
                    miss+=1
                else:
                    j=min(found,key=lambda j:abs(j-target))
                    edges.append(.10*abs(target-j))
                    found.remove(j)
            false+=len(found)
    return [mode,cm,way,layout,deg,len(mae),sum(mae),len(flicker),sum(flicker),
            len(edges),sum(edges),miss,false,scanner.rejected]


if __name__=="__main__":
    with tempfile.TemporaryDirectory() as tmp, Path(sys.argv[1]).open("x") as stream:
        compare.replay=compare.native(tmp)
        writer=csv.writer(stream)
        writer.writerow("mode cm way layout deg points abs_m pairs flicker_m hits edge_abs_m miss extra rejected".split())
        modes=("legacy","old","new") if "--legacy" in sys.argv else ("old","new")
        for case in product(modes,(7,13),("up","down"),(131,132,133),(0,-20,20)):
            writer.writerow(run(*case))
