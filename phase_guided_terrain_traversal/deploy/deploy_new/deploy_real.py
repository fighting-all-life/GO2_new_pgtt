"""Go2 real-robot entry point for the frozen ascent policy."""
import argparse
import time
import numpy as np
from .controller import Controller, HOME_POSE, decode_heightmap


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--network')
    parser.add_argument('--command_type',choices=('controller','fixed'),default='controller')
    parser.add_argument('--vx',type=float,default=.2)
    parser.add_argument('--vy',type=float,default=0.)
    parser.add_argument('--yaw',type=float,default=0.)
    parser.add_argument('--map-hz',type=float,default=50.)
    parser.add_argument('--offline',action='store_true')
    args = parser.parse_args()
    command = np.array([args.vx,args.vy,args.yaw])
    if not np.isfinite(command).all():
        parser.error('Command must be finite')
    policy = Controller(args.map_hz)
    if args.offline:
        for rise in (0.,.13,.16,.20):
            grid = np.zeros((11,9))
            grid[:4] = rise
            print(rise, policy.target(np.zeros(3), [0,0,-1], HOME_POSE, np.zeros(12), grid, command))
        return

    from deploy import deploy_real as original

    class Go2(original.Custom):
        def __init__(self):
            super().__init__(load_single_policy=False)
            self.map_sample = None
            self.state_sample = None

        def LowStateMessageHandler(self, msg):
            super().LowStateMessageHandler(msg)
            self.state_sample = (time.monotonic(), msg)

        def HeightMapMessageHandler(self, msg):
            try:
                self.map_sample = (time.monotonic(), decode_heightmap(msg))
            except (ValueError, TypeError, BufferError):
                self.map_sample = None

        def LowCmdWrite(self):
            sample = self.state_sample
            if sample is None:
                return
            grid = self.map_sample
            now = time.monotonic()
            if now-sample[0] > .1 or grid is None or now-grid[0] > max(.25, 3/args.map_hz):
                if self.firstRun:
                    return
                if not self.emergency:
                    print('Sensor stream unavailable; ending policy control.',flush=True)
                self.emergency = True
            if self.emergency or self.remote_controller.button[original.KeyMap.A]:
                self.policy_armed = False
            super().LowCmdWrite()

        def run_policy(self):
            try:
                _, msg = self.state_sample
                _, grid = self.map_sample
                cmd = command if args.command_type == 'fixed' else original.cmd_scale * np.array(
                    [self.remote_controller.ly,-self.remote_controller.lx,-self.remote_controller.rx])
                motors = [msg.motor_state[i] for i in original.reorder]
                return policy.target(msg.imu_state.gyroscope, original.get_gravity_orientation(msg.imu_state.quaternion),
                                     np.array([m.q for m in motors]), np.array([m.dq for m in motors]), grid, cmd)
            except (TypeError, ValueError, RuntimeError) as exc:
                print(f'Ending policy control: {exc}',flush=True)
                self.emergency = True
                self.policy_armed = False
                return self.policy_target

    input('Go2 will take low-level control and stand. Press Enter to continue. ')
    if args.network:
        original.ChannelFactoryInitialize(0,args.network)
    else:
        original.ChannelFactoryInitialize(0)
    robot = Go2()
    robot.Init()
    robot.Start()
    try:
        while robot.percent_6 < 1:
            time.sleep(.1)
    except KeyboardInterrupt:
        robot.emergency = True
        while not robot.firstRun and robot.percent_6 < 1:
            time.sleep(.1)


if __name__ == '__main__':
    main()
