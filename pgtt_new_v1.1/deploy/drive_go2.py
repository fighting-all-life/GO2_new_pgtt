"""Record a MuJoCo trial or drive it from a browser on localhost."""
import argparse
import io
import sys
import os
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread
import time

os.environ.setdefault('MUJOCO_GL', 'osmesa')
import imageio_ffmpeg
import mujoco
import torch
from PIL import Image
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from deploy.deploy_new.controller import Controller
from evaluation.paired_stairs import scene, stair_scan

PAGE = """<!doctype html><meta charset=utf-8><title>Go2 · MuJoCo</title>
<style>body{background:#152026;color:white;font:18px system-ui;text-align:center}img{width:min(90vw,800px)}</style>
<h1>Go2 · MuJoCo</h1><img id=view><p>W / S 前进、后退　 A / D 左转、右转　 松开停止　 R 复位</p>
<script>
const held=new Set(); let reset=false;
onkeydown=e=>{const k=e.key.toLowerCase();if('wasdr'.includes(k)){e.preventDefault();held.add(k);if(k==='r')reset=true}};
onkeyup=e=>held.delete(e.key.toLowerCase());onblur=()=>held.clear();
async function tick(){try{const keys=[...held].filter(k=>k!=='r').join('');
const r=await fetch('/frame?k='+keys+(reset?'&reset=1':''),{cache:'no-store'});reset=false;
if(r.ok){const url=URL.createObjectURL(await r.blob());const old=view.src;view.src=url;if(old.startsWith('blob:'))URL.revokeObjectURL(old)}}
finally{setTimeout(tick,40)}}tick()
</script>"""


class Restart(Exception):
    pass


class Demo:
    def __init__(self):
        self.frame = None
        self.keys = ''
        self.last_request = 0.
        self.reset = False
        self.renderer = None
        self.tick = 0

    def command(self, *_):
        k = self.keys
        return (.6*('w' in k)-.3*('s' in k), 0., .65*(('a' in k)-('d' in k)))

    def draw(self, model, data, *_):
        if self.renderer is None:
            self.renderer = mujoco.Renderer(model, height=480,width=640)
            self.camera = mujoco.MjvCamera()
            self.camera.distance = 3.1
            self.camera.azimuth = 100
            self.camera.elevation = -14
        if self.tick % 8 == 0:
            self.camera.lookat[:] = data.qpos[:3] + [.22,0,.03]
            self.renderer.update_scene(data,camera=self.camera)
            rgb = self.renderer.render()
            if writer:
                writer.send(rgb.tobytes())
            else:
                buf = io.BytesIO()
                Image.fromarray(rgb).save(buf,format='JPEG',quality=82)
                self.frame = buf.getvalue()
                while time.monotonic()-self.last_request > .7:
                    time.sleep(.05)
                if self.reset:
                    self.reset = False
                    raise Restart
                time.sleep(.025)
        self.tick += 1


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        from urllib.parse import urlsplit,parse_qs
        url=urlsplit(self.path)
        if url.path == '/':
            payload,mime=PAGE.encode(),'text/html; charset=utf-8'
        elif url.path == '/frame':
            q=parse_qs(url.query)
            demo.keys=q.get('k',[''])[0]
            demo.reset |= q.get('reset')==['1']
            demo.last_request=time.monotonic()
            payload,mime=demo.frame,'image/jpeg'
            if payload is None:
                self.send_error(503)
                return
        else:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header('Content-Type',mime)
        self.send_header('Content-Length',str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self,*args):
        pass


def trial(args):
    model, edge, tread, y, heights, _ = scene(str(args.cm), args.direction, args.layout)
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key('home').id)
    data.qpos[1] = y
    data.qpos[2] += heights[0]
    mujoco.mj_forward(model, data)
    policy = Controller(50, stabilized=True, fine_tune=args.tuned)
    while not writer or data.time < args.seconds:
        demo.draw(model, data)
        if (demo.tick - 1) % 4 == 0:
            rot = data.site('imu').xmat.reshape(3,3)
            yaw = np.arctan2(rot[1,0], rot[0,0])
            grid = stair_scan(data.qpos[:2], yaw, edge, tread, heights)
            cmd = (args.vx if data.time >= args.wait else 0., 0., 0.) if writer else demo.command()
            data.ctrl[:] = policy.target(data.sensor('gyro').data, -rot[2], data.qpos[7:],
                                         data.qvel[6:], grid, cmd, yaw=yaw)
        mujoco.mj_step(model, data)
        if data.site('imu').xmat[8] < .5:
            return "fall"
    return "finished"


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--record',type=Path)
    parser.add_argument('--port',type=int,default=8765)
    parser.add_argument('--cm',type=int,default=13)
    parser.add_argument('--layout',type=int,default=41)
    parser.add_argument('--direction',choices=['up','down'],default='up')
    parser.add_argument('--wait',type=float,default=5.)
    parser.add_argument('--seconds',type=float,default=22.)
    parser.add_argument('--vx',type=float,default=.2)
    parser.add_argument('--tuned',action='store_true')
    args=parser.parse_args()
    demo=Demo()
    torch.set_num_threads(1)
    writer=None
    if args.record:
        writer=imageio_ffmpeg.write_frames(str(args.record),(640,480),fps=25,codec='libx264',output_params=['-movflags','+faststart'])
        writer.send(None)
    else:
        server=ThreadingHTTPServer(('127.0.0.1',args.port),Handler)
        Thread(target=server.serve_forever,daemon=True).start()
    with torch.inference_mode():
        while True:
            try:
                result=trial(args)
                print(result,flush=True)
            except Restart:
                pass
            finally:
                if demo.renderer:
                    demo.renderer.close()
                    demo.renderer=None
                demo.tick=0
            if writer:
                writer.close()
                break
