"""Short-horizon fall recovery from the local scan, IMU and joint odometry."""
import mujoco as mj
import numpy as np
import torch
from sagittal_gain import sagittal_multiplier


class Recovery:
    def __init__(self, model, policy, frequency, gain, delay):
        self.model = model
        self.policy = policy
        self.frequency = frequency
        self.gain = gain
        self.delay = delay
        self.data = mj.MjData(model)
        self.skip = 0
        self.mode = 0
        rows, cols = np.indices((11, 9))
        self.grid = np.stack(((5-rows)*.1, (4-cols)*.1), axis=-1).reshape(-1, 2)

    def placement(self, mode, gravity, gyro, phase):
        # Recovery places feet toward the falling side and bends the opposite legs.
        displacement = np.clip(-gravity[1] + .11*gyro[0], -.65, .65)
        side = np.array([-1,1,-1,1])
        offset = np.zeros((4,3))
        if mode:
            direction = 1 if mode <= 2 else -1
            magnitude = (1.0 if mode % 2 else 1.8)*direction
            offset[:,0] = magnitude * (.45*displacement + .09*side)
            knee = magnitude * (-side*displacement) * (.65+.25*np.sin(phase))
            offset[:,1] = -.5*knee
            offset[:,2] = knee
        return offset.ravel()

    def initialize(self, measured, scan, gyro, gravity, target):
        sd = self.data
        model = self.model
        mj.mj_resetData(model, sd)
        up = -np.array(gravity)
        up /= np.linalg.norm(up)
        pitch = -np.arcsin(np.clip(up[0], -1, 1))
        roll = np.arctan2(up[1], up[2])
        cr,sr = np.cos(roll/2), np.sin(roll/2)
        cp,sp = np.cos(pitch/2), np.sin(pitch/2)
        sd.qpos[:3] = 0
        sd.qpos[3:7] = (cr*cp, sr*cp, cr*sp, -sr*sp)
        sd.qpos[7:] = measured.qpos[7:]
        sd.qvel[3:6] = gyro
        sd.qvel[6:] = measured.qvel[6:]
        rot = np.empty(9)
        mj.mju_quat2Mat(rot, sd.qpos[3:7])
        sd.qvel[:3] = rot.reshape(3,3) @ (measured.sensor('local_linvel').data - np.cross(gyro, model.site('imu').pos))
        sd.mocap_pos[:,:2] = self.grid
        sd.mocap_pos[:,2] = scan - measured.qpos[2] - .4
        sd.ctrl[:] = target
        mj.mj_forward(model, sd)

    def simulate(self, mode, phase, scan, action, pose, command):
        sd = self.data
        model = self.model
        worst = 0.
        phase = phase.copy()
        for tick in range(15):
            mat = sd.site('imu').xmat.reshape(3,3)
            gyro = sd.sensor('gyro').data
            tilt = np.linalg.norm(mat[2,:2])
            worst = max(worst, tilt)
            if mat[2,2] < .45:
                return 5. + (15-tick)*.05
            yaw = np.arctan2(mat[1,0],mat[0,0])
            c,s = np.cos(yaw),np.sin(yaw)
            points = sd.qpos[:2] + self.grid @ np.array([[c,s],[-s,c]])
            rows = np.clip(np.rint(5-10*points[:,0]).astype(int),0,10)
            cols = np.clip(np.rint(4-10*points[:,1]).astype(int),0,8)
            z = scan[9*rows+cols]
            obs = np.r_[gyro,-mat[2],sd.qpos[7:]-pose,sd.qvel[6:],np.cos(phase),np.sin(phase),
                        z-z.min(),self.frequency,action,command]
            action = self.policy(torch.tensor(obs,dtype=torch.float32)).numpy()
            target = pose + .5*action*sagittal_multiplier(z.reshape(11,9),self.gain)
            target += self.placement(mode,-mat[2],gyro,phase)
            if not self.delay:
                sd.ctrl[:] = target
            for _ in range(4):
                mj.mj_step(model,sd)
            sd.ctrl[:] = target
            mj.mj_forward(model,sd)
            phase += 2*np.pi*self.frequency*.02
        return worst + .8*np.linalg.norm(sd.site('imu').xmat.reshape(3,3)[2,:2]) + .055*abs(sd.sensor('gyro').data[0]) - .35*sd.qpos[0]

    def correct(self, measured, phase, scan, action, pose, target, gyro, gravity, command):
        danger = abs(gravity[1] - .11*gyro[0])
        if danger < .12:
            self.mode = self.skip = 0
        elif self.skip:
            self.skip -= 1
        else:
            costs = []
            for mode in range(5):
                self.initialize(measured, scan, gyro, gravity, measured.ctrl)
                costs.append(self.simulate(mode, phase, scan, action, pose, command))
                if mode == 0 and costs[0] < .65:
                    break
            self.mode = int(np.argmin(costs)) if min(costs) < costs[0]-.08 else 0
            self.skip = 4
        return target + self.placement(self.mode, gravity, gyro, phase)
