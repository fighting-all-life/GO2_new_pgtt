"""Compensate one control period using local height samples and base odometry."""
from pathlib import Path
import xml.etree.ElementTree as ET
import mujoco as mj
import numpy as np
import torch
from observation_stress import ObservationStress
from sagittal_gain import sagittal_multiplier


def create_replica():
    folder=Path('go2/xmls')
    xml=ET.parse(folder/'scene_mjx_feetonly.xml')
    world=xml.find('worldbody')
    world.find("geom[@name='floor']").set('pos','0 0 -4')
    for i in range(11):
        for j in range(9):
            b=ET.SubElement(world,'body',name=f'cell_{i}_{j}',mocap='true')
            ET.SubElement(b,'geom',type='box',size='.05 .05 .4',contype='2',conaffinity='1')
    assets={p.name:p.read_bytes() for p in [*folder.glob('*.xml'),*(folder/'assets').glob('*.obj')]}
    model=mj.MjModel.from_xml_string(ET.tostring(xml.getroot(),encoding='unicode'),assets)
    model.dof_damping[6:]=.5
    model.actuator_gainprm[:,0]=40
    model.actuator_biasprm[:,1]=-40
    model.opt.timestep=.005
    return model


class PredictiveDrive(ObservationStress):
    def __init__(self, model, policy):
        super().__init__('motor',0)
        self.model = model
        self.policy = policy
        self.shadow=mj.MjData(model)

    def correct(self, measured, phase, scan, action, pose):
        # Translate the estimated local map so that the current base is the origin.
        model = self.model
        sd=self.shadow
        mj.mj_resetData(model,sd)
        rot=measured.site('imu').xmat.reshape(3,3)
        yaw=np.arctan2(rot[1,0],rot[0,0])
        c,s=np.cos(yaw),np.sin(yaw)
        rot=np.array([[c,s,0],[-s,c,0],[0,0,1]])@rot
        quat=np.empty(4)
        mj.mju_mat2Quat(quat,rot.ravel())
        sd.qpos[:3]=0
        sd.qpos[3:7]=quat
        sd.qpos[7:]=measured.qpos[7:]
        gyro=measured.sensor('gyro').data
        sd.qvel[3:6]=gyro
        sd.qvel[6:]=measured.qvel[6:]
        # Correct for the IMU's lever arm when converting site velocity to base velocity.
        sd.qvel[:3]=rot@(measured.sensor('local_linvel').data-np.cross(gyro,model.site('imu').pos))
        rows,cols=np.indices((11,9))
        sd.mocap_pos[:,0]=((5-rows)*.1).ravel()
        sd.mocap_pos[:,1]=((4-cols)*.1).ravel()
        sd.mocap_pos[:,2]=scan - measured.qpos[2] - .4
        sd.ctrl[:]=pose if self.previous_target is None else self.previous_target
        mj.mj_forward(model,sd)
        for _ in range(4):
            mj.mj_step(model,sd)
        mj.mj_forward(model,sd)
        next_phase=phase + 2*np.pi*getattr(self,'frequency',2.)*.02
        obs=np.r_[sd.sensor('gyro').data,-sd.site('imu').xmat.reshape(3,3)[2],
                  sd.qpos[7:]-pose,sd.qvel[6:],np.cos(next_phase),np.sin(next_phase),
                  scan-scan.min(),getattr(self,'frequency',2.),action,getattr(self,'command',(.6,0.,0.))]
        predicted=self.policy(torch.tensor(obs,dtype=torch.float32)).numpy()
        return pose+.5*predicted*sagittal_multiplier(scan.reshape(11,9),getattr(self,'gain',1.5))

