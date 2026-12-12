"""MuJoCo straight stair scenes and landing checks for the frozen ensemble."""
import copy
import hashlib
from functools import lru_cache
from pathlib import Path
import sys
from xml.etree import ElementTree as ET

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0,str(REPO))

GRID_X, GRID_Y = np.meshgrid(np.linspace(.5,-.5,11),np.linspace(.4,-.4,9),indexing='ij')
FEET = ('FR','FL','RR','RL')

@lru_cache(maxsize=48)
def scene(profile, direction, layout):
    rng = np.random.default_rng(793101+layout)
    tread = rng.uniform(.28,.40)
    edge = rng.uniform(.85,1.15)
    lateral = rng.uniform(-.12,.12)
    increments = np.array([.10,.18,.13]*2 if profile=='mixed' else [float(profile)/100]*6)
    heights = np.r_[0.,np.cumsum(increments)]
    if direction=='down':
        heights=heights[-1]-heights
    folder=REPO/'go2/xmls'
    xml=ET.parse(folder/'scene_mjx_feetonly.xml')
    body=xml.find('worldbody')
    for i,height in enumerate(heights):
        if height<=1e-8:
            continue
        left = edge+(i-1)*tread if i else -5.
        right = edge+i*tread if i<6 else edge+12
        ET.SubElement(body,'geom',name=f'landing_{i}',type='box',contype='2',conaffinity='1',
                      size=f'{(right-left)/2} 5 {height/2}',
                      pos=f'{(left+right)/2} 0 {height/2}')
    assets={p.name:p.read_bytes() for p in (*folder.glob('*.xml'),*(folder/'assets').glob('*.obj'))}
    source=ET.tostring(xml.getroot(),encoding='utf-8')
    model=mujoco.MjModel.from_xml_string(source.decode(),assets=assets)
    model.opt.timestep=.005
    model.actuator_gainprm[:,0]=60.
    model.actuator_biasprm[:,1:3]=[-60.,-3.]
    model.dof_damping[6:]=.5
    return model,edge,tread,lateral,heights,hashlib.sha256(source).hexdigest()

def stair_scan(base_xy, yaw, edge, tread, heights):
    x = base_xy[0] + np.cos(yaw)*GRID_X - np.sin(yaw)*GRID_Y
    y = base_xy[1] + np.sin(yaw)*GRID_X + np.cos(yaw)*GRID_Y
    indices = np.clip(np.floor((x-edge)/tread).astype(int)+1, 0, 6)
    return np.where(abs(y)<=5, heights[indices], 0.)


def run(case, observe=None, *, initial_roll_deg=0., controller=None, speed=.4,
        lateral_speed=0., friction=None, deadline=12., scan=stair_scan):
    mode,path,profile,direction,angle,layout=case
    model,edge,tread,lateral,heights,scene_hash=scene(profile,direction,layout)
    if friction is not None:
        model = copy.copy(model)
        model.geom_friction[:,0] = friction
    policy=controller
    policy.reset()
    data=mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model,data,model.key('home').id)
    data.qpos[1]=lateral
    data.qpos[2]+=heights[0]
    yaw=np.deg2rad(angle)
    data.qpos[3:7]=[np.cos(yaw/2),0,0,np.sin(yaw/2)]
    if initial_roll_deg:
        half_roll = np.deg2rad(initial_roll_deg) / 2
        cy, sy = np.cos(yaw/2), np.sin(yaw/2)
        cr, sr = np.cos(half_roll), np.sin(half_roll)
        data.qpos[3:7] = [cy*cr, cy*sr, sy*sr, sy*cr]
    mujoco.mj_forward(model,data)
    feet=np.array([model.geom(foot).id for foot in FEET])
    stop=None
    first=last=np.nan
    roll_peak=0.
    collision_ticks=0
    status='timeout'
    limit = round(deadline / model.opt.timestep)
    for tick in range(limit + 1001):
        rotation=data.site('imu').xmat.reshape(3,3)
        roll=np.rad2deg(np.arctan2(rotation[2,1],rotation[2,2]))
        pitch=np.rad2deg(np.arcsin(-np.clip(rotation[2,0],-1,1)))
        roll_peak=max(roll_peak,abs(roll))
        if rotation[2,2]<.5:
            status='fall'
            break
        if observe is not None:
            observe(model, data, edge, feet)
        positions=data.geom_xpos[feet]
        if np.isnan(first) and positions[:,0].max()>=edge:
            first=data.time
        final_edge=edge+5*tread
        if stop is None and positions[:,0].min()>=final_edge:
            stop=data.qpos[:2].copy()
            last=data.time
        if np.max(abs(positions[:,1]))>=5:
            status='left_staircase'
            break
        if stop is not None:
            if max(abs(roll),abs(pitch))>=10 or np.linalg.norm(data.qpos[:2]-stop)>=.1 or positions[:,0].min()<final_edge:
                status='unstable_landing'
                break
            if data.time-last>=5-1e-6:
                status='success'
                break
        elif tick>=limit:
            break
        contacts=data.contact
        active=contacts.dist[:data.ncon]<=0
        foot_contacts=np.isin(contacts.geom[:data.ncon],feet).any(axis=1)
        collision_ticks+=int(np.any(active & foot_contacts & (abs(contacts.frame[:data.ncon,2])<.5)))
        if tick%4==0:
            yaw=np.arctan2(rotation[1,0],rotation[0,0])
            ground=scan(data.qpos[:2],yaw,edge,tread,heights)
            data.ctrl[:]=policy.target(data.sensor('gyro').data,-rotation[2],data.qpos[7:],data.qvel[6:],
                                       ground,[speed,lateral_speed,0.] if stop is None else [0.,0.,0.],
                                       **({'yaw':yaw} if controller is not None else {}))
        mujoco.mj_step(model,data)
    return [mode,policy_hashes[mode],scene_hash,profile,direction,angle,layout,edge,tread,lateral,
            status,first,last,data.time,roll_peak,collision_ticks,*data.qpos[:3]]

