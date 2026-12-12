"""Go2 real-robot entry point for the frozen ascent policy."""
import argparse
import atexit
from .diagnostics import Recorder, TimedPublisher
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
    parser.add_argument('--record', metavar='NEW.jsonl', help='Optional asynchronous diagnostic trace')
    parser.add_argument('--policy_mode', choices=('ensemble','ensemble_stable','ensemble_stable_tuned'), default='ensemble_stable')
    parser.add_argument('--speed-assist', action='store_true',
                        help='Enable terrain speed adjustments, including ascent feedforward')
    parser.add_argument('--heading-assist', action='store_true',
                        help='Enable heading and directional drift corrections')
    parser.add_argument('--offline',action='store_true')
    args = parser.parse_args()
    stable_mode = args.policy_mode in ('ensemble_stable', 'ensemble_stable_tuned')
    if (args.speed_assist or args.heading_assist) and not stable_mode:
        parser.error('Command assists require ensemble_stable or ensemble_stable_tuned')
    if not np.isfinite(args.map_hz) or args.map_hz <= 0:
        parser.error('--map-hz must be positive and finite')
    command = np.array([args.vx,args.vy,args.yaw])
    if not np.isfinite(command).all():
        parser.error('Command must be finite')
    policy = Controller(args.map_hz, stabilized=stable_mode,
                        fine_tune=args.policy_mode == 'ensemble_stable_tuned',
                        speed_assist=args.speed_assist, heading_assist=args.heading_assist)
    if stable_mode:
        print(f'{args.policy_mode}: speed_assist={args.speed_assist}, heading_assist={args.heading_assist}')
    if args.offline:
        for rise in (0.,.13,.16,.20):
            grid = np.zeros((11,9))
            grid[:4] = rise
            print(rise, policy.target(np.zeros(3), [0,0,-1], HOME_POSE, np.zeros(12), grid, command))
        return

    from deploy import deploy_real as original

    recorder = Recorder(args.record) if args.record else None
    if recorder:
        atexit.register(recorder.close)

    class Go2(original.Custom):
        def __init__(self):
            super().__init__(load_single_policy=False)
            self.map_sample = None
            self.state_sample = None

        def LowStateMessageHandler(self, msg):
            received = time.monotonic_ns()
            super().LowStateMessageHandler(msg)
            self.state_sample = (received / 1e9, msg)
            if recorder:
                recorder.emit('state', t_state_recv_ns=received, tick=getattr(msg, 'tick', None),
                              q_actual=[float(m.q) for m in msg.motor_state[:12]],
                              base_rpy=list(msg.imu_state.rpy), ang_vel=list(msg.imu_state.gyroscope))

        def HeightMapMessageHandler(self, msg):
            try:
                received = time.monotonic_ns()
                grid = decode_heightmap(msg)
                self.map_sample = (received / 1e9, grid)
                if recorder:
                    stamp = getattr(getattr(msg, 'header', None), 'stamp', None)
                    source = (int(stamp.sec)*10**9 + int(stamp.nanosec)
                              if hasattr(stamp, 'sec') and hasattr(stamp, 'nanosec') else None)
                    recorder.emit('map', t_map_recv_ns=received, t_map_stamp_ns=source,
                                  heightmap_99=grid.ravel().tolist())
            except (ValueError, TypeError, BufferError):
                self.map_sample = None
                if recorder:
                    recorder.emit("invalid_map", t_map_recv_ns=received)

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
                state_time, msg = self.state_sample
                map_time, grid = self.map_sample
                cmd = command if args.command_type == 'fixed' else original.cmd_scale * np.array(
                    [self.remote_controller.ly,-self.remote_controller.lx,-self.remote_controller.rx])
                motors = [msg.motor_state[i] for i in original.reorder]
                start = time.monotonic_ns() if recorder else None
                options = {'yaw': msg.imu_state.rpy[2]} if args.heading_assist else {}
                target = policy.target(msg.imu_state.gyroscope, original.get_gravity_orientation(msg.imu_state.quaternion),
                                     np.array([m.q for m in motors]), np.array([m.dq for m in motors]), grid, cmd, **options)
                if recorder:
                    recorder.emit('policy', t_policy_start_ns=start, t_policy_end_ns=time.monotonic_ns(),
                                  t_map_used_ns=round(map_time*1e9), t_state_used_ns=round(state_time*1e9),
                                  cmd_vel=cmd.tolist())
                return target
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
    if recorder:
        robot.lowcmd_publisher = TimedPublisher(robot.lowcmd_publisher, recorder)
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
