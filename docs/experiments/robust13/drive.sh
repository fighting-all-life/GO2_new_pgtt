#!/bin/bash
set -eu
cd /data/Neu/ZhangXingMing_2500963/Pgtt/phase_guided_terrain_traversal
d=../docs/experiments/robust13
p=/data/Neu/.conda/envs/unitree-mjlab-120/bin/python
"$p" -u "$d/fit_mirror.py" --delay > "$d/mirror_delay.log" 2>&1
while [ ! -s "$d/mirror_14.json" ]; do sleep 5; done
"$p" - "$d" <<'PY'
import json, sys
from pathlib import Path
d=Path(sys.argv[1])
cfg=json.loads((d/'mirror_14.json').read_text())
cfg['params_for_20ms_drive']=json.loads((d/'mirror_delay_14.json').read_text())['params']
(d/'mirror_drive.json').write_text(json.dumps(cfg,indent=2))
PY
for cm in 13 20; do
  "$p" "$d/verify.py" "$d/mirror_drive.json" "0.$cm" > "$d/mirror_drive_${cm}.tmp"
  mv "$d/mirror_drive_${cm}.tmp" "$d/mirror_drive_${cm}.csv"
done
