"""Simulation-only bounded posture ablation. No access to terrain truth or step index."""
import numpy as np

from deploy.deploy_new.controller import Controller


class Landing(Controller):
    def __init__(self, gains):
        super().__init__(50, stabilized=True)
        self.stop_gain, self.descent_gain = gains

    def reset(self):
        super().reset()
        self.balance = np.zeros(4)

    def target(self, gyro, gravity, q, dq, heights, command, *, yaw=None):
        prev = self.balance
        target = super().target(gyro,gravity,q,dq,heights,command,yaw=yaw)
        g = np.asarray(heights).reshape(11,9)
        descent = np.clip((np.median(g[-3:])-np.median(g[:3])-.055)/.10,0,1)
        stopping = not np.any(command)
        p = gravity[0]+.065*gyro[1]
        r = -gravity[1]+.045*gyro[0]
        pitch = self.stop_gain*p if stopping else self.descent_gain*descent*max(0.,p-.045)
        roll = .65*self.stop_gain*r if stopping else 0.
        change = np.clip([pitch+roll,pitch-roll,-pitch+roll,-pitch-roll],-.20,.20)
        self.balance = prev + np.clip(change-prev,-.08,.08)
        return target + (self.balance[:,None]*[0.,-.5,1.]).ravel()
