"""Compare matched synthetic Go2 grids in open-loop and MuJoCo. Run with the PGTT environment."""
import argparse
import csv
import ctypes as ct
from itertools import product
from multiprocessing import get_context
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import paired_stairs as sim
from deploy.deploy_new.controller import Controller
from landing import Landing

GAINS = {"stop":(.8,0.), "gentle":(.8,.45), "balance":(1.2,.90)}
SMOOTH = {"mild": .5, "soft": 1.}
STOPS = {"fast":2, "slow":7, "slower":10}
PROJECT = ("arrival", "project")

SRC = sim.REPO / "ros_ws/src"
PARAMS = yaml.safe_load((SRC/"elevation_mapping/config/robots/build_in_odom.yaml").read_text())[
    "/**"]["ros__parameters"]["stair_fusion"]
RADIUS = yaml.safe_load((SRC/"grid_map_filter_node/config/filters_demo.yaml").read_text())[
    "grid_map_filters_node"]["ros__parameters"]["filters"]["filter1"]["params"]["fill_hole_radius"]
CFG = np.array([PARAMS[k] for k in ("noise_floor","variance_rate","memory_s","edge_m","drift_limit_m")]
               + [RADIUS,0.,1.], dtype=np.float64)
AX = (np.arange(50)-24.5)*.03
X, Y = np.meshgrid(AX, AX, indexing="ij")


def native(tmp):
    lib = Path(tmp)/"grid.so"
    subprocess.run(["g++","-std=c++14","-O3","-Wall","-Wextra","-Werror","-fPIC","-shared",
                    "-I"+str(SRC/"elevation_mapping/include"), "-I"+str(SRC/"heightmap_node/include"),
                    str(HERE/"replay.cpp"), "-o", str(lib)], check=True)
    global lookup
    obj=ct.CDLL(str(lib))
    func = obj.replay
    ptr = lambda dt: np.ctypeslib.ndpointer(dt, flags="C_CONTIGUOUS")
    func.argtypes = [ptr(np.float32),ptr(np.float32),ptr(np.int32),ptr(np.float32),
                     ct.c_float,ct.c_float,ct.c_int,ptr(np.float64)]
    func.restype = ct.c_int
    lookup=obj.lookup
    lookup.argtypes=[ptr(np.float32),ptr(np.int32),ptr(np.float32),ptr(np.float64)]
    lookup.restype=ct.c_int
    return func


class LostMap(Exception):
    pass


class Scanner:
    def __init__(self, mode, seed, stress, *, radius=RADIUS):
        self.mode, self.stress = mode, stress
        self.radius = radius
        self.state = np.full((50,50,6), np.nan, np.float32)
        self.rng = np.random.default_rng(641907+seed)
        self.origin = self.last = self.pending = None
        self.t = self.rejected = self.observed = 0
        self.times = []

    def acquire(self, xy, yaw, edge, tread, heights):
        origin = np.rint(xy/.03).astype(int)
        if self.origin is not None:
            shift = self.origin-origin
            if shift.any():
                self.state = np.roll(self.state, shift, axis=(0,1))
                for axis,d in enumerate(shift):
                    if d:
                        view = self.state.swapaxes(0,axis)
                        if d>0:
                            view[:d]=np.nan
                        else:
                            view[d:]=np.nan
        self.origin = origin
        x0,y0 = origin*.03
        x = X+x0
        z = heights[np.clip(np.floor((x-edge)/tread).astype(int)+1,0,6)]
        c,s = np.cos(yaw),np.sin(yaw)
        if self.stress:
            # Residual tilt after TF, vertical vibration, spikes, dropout, short blind patch.
            phase = self.observed
            z += .012*np.sin(.35*phase) + X*np.deg2rad(1.6)*np.cos(.7*phase)
            z += self.rng.normal(0,.009,z.shape)
            mask = self.rng.random(z.shape)
            z[mask < .18] = np.nan
            z[mask > .989] += .14
            z[(mask > .977)&(mask <= .989)] -= .14
            if phase > 0:
                z[(np.abs(X)<.125)&(np.abs(Y)<.095)]=np.nan
        ix = np.floor(25+(xy[0]-x0+c*sim.GRID_X-s*sim.GRID_Y)/.03)
        iy = np.floor(25+(xy[1]-y0+s*sim.GRID_X+c*sim.GRID_Y)/.03)
        index = (ix*50+iy).astype(np.int32)
        out = np.empty((50,50) if self.mode in PROJECT else index.shape, dtype=np.float32)
        self.observed += 1
        start = time.perf_counter_ns()
        config = CFG.copy()
        config[5] = self.radius
        config[6] = SMOOTH.get(self.mode,0.)
        config[7] = self.mode!="old"
        missing = replay(self.state,z.astype(np.float32),index,out,self.t*.02,.1,
                         2 if self.mode in PROJECT else int(self.mode!="old"),config)
        self.times.append((time.perf_counter_ns()-start)/1e6)
        if missing:
            self.rejected += 1
            return None
        if self.mode in PROJECT:
            return (origin,out)
        return out

    def __call__(self, *args):
        if self.mode == "ideal":
            return sim.stair_scan(*args)
        if self.t % 5 == 0:
            pending = self.acquire(*args)
            if pending is not None:
                self.pending = (self.t,pending)
        if self.pending is not None and (self.last is None or self.t-self.pending[0]>=2):
            self.last,self.pending = self.pending,None
            self.cached = None
        if self.last is None or self.t-self.last[0] > 12:
            raise LostMap
        self.t += 1
        if self.mode in PROJECT:
            if self.mode=="arrival" and self.cached is not None:
                return self.cached
            (x0,y0),raster = self.last[1]
            xy,yaw = args[:2]
            c,s = np.cos(yaw), np.sin(yaw)
            ix=np.floor(25+(xy[0]-.03*x0+c*sim.GRID_X-s*sim.GRID_Y)/.03)
            iy=np.floor(25+(xy[1]-.03*y0+s*sim.GRID_X+c*sim.GRID_Y)/.03)
            if np.any((ix<0)|(ix>=50)|(iy<0)|(iy>=50)):
                raise LostMap
            index=(ix*50+iy).astype(np.int32)
            out=np.empty((11,9),np.float32)
            if lookup(raster,index,out,CFG):
                raise LostMap
            self.cached=out
            return out
        return self.last[1]


def task(case):
    mode,cm,way,angle,layout,condition = case
    seed = layout*100000 + (angle+90)*100 + int(cm) + 50000*(way=="up")
    scan = Scanner(mode,seed,condition!="clean")
    policy = Landing(GAINS[mode]) if mode in GAINS else Controller(50,stabilized=True)
    policy.stop_steps = STOPS.get(mode,4)
    _,edge,tread,y0,_,sha = sim.scene(cm,way,layout)
    params = sim.REPO/"policies/new_policies/go2_stair_ascent_high.json"
    sim.policy_hashes = {mode:sim.hashlib.sha256(params.read_bytes()).hexdigest()}
    force = 60. * (-1 if layout%2 else 1) if condition=="push" else 0.
    tick = None
    def observe(model,data,edge,feet):
        nonlocal tick
        if tick is None and data.geom_xpos[feet,0].max() >= edge:
            tick=0
        if tick is not None:
            data.xfrc_applied[model.jnt_bodyid[0],1] = force if tick<20 else 0.
            tick+=1
    try:
        r = sim.run((mode,None,cm,way,angle,layout), observe=observe,controller=policy,
                    speed=.2,friction=.35 if condition=="slip" else None,
                    deadline=max(12.,2+(edge+5*tread+.25)/.2),scan=scan)
        metrics = [r[10],r[11],r[12],r[13],r[14],r[15],r[16],r[17]-y0]
    except LostMap:
        metrics = ["lost_map"]+[np.nan]*7
    return [*case,*metrics,scan.observed,scan.rejected,
            np.percentile(scan.times,95) if scan.times else np.nan,sha,sim.policy_hashes[mode]]

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    p.add_argument("--workers",type=int,default=12)
    p.add_argument("--layouts",type=int,nargs="+",default=[71,72,73,74,75])
    p.add_argument("--conditions",nargs="+",choices=["clean","noise","push","slip"],
                   default=["clean","noise","push","slip"])
    p.add_argument("--modes",nargs="+",choices=["old","new","ideal",*GAINS,*STOPS,*SMOOTH,*PROJECT],default=["old","new","ideal"])
    args = p.parse_args()
    cases = product(args.modes,["7","13"],["up","down"],[0,-20,20],args.layouts,args.conditions)
    with tempfile.TemporaryDirectory() as tmp:
        replay = native(tmp)
        with args.out.open("x") as stream, get_context("fork").Pool(args.workers) as pool:
            writer=csv.writer(stream)
            writer.writerow(("mode cm way angle layout condition status first_s last_s end_s peak_roll_deg "
                             "collision_ticks x dy observed rejected kernel_p95_ms scene_sha config_sha").split())
            for row in pool.imap_unordered(task,cases):
                writer.writerow(row)
                stream.flush()
