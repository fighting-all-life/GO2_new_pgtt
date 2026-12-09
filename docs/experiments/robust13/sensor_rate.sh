#!/bin/bash
set -eu
cd /data/Neu/ZhangXingMing_2500963/Pgtt/phase_guided_terrain_traversal
d=../docs/experiments/robust13
p=/data/Neu/.conda/envs/unitree-mjlab-120/bin/python
for case in 13 fresh 20; do
  args=(.13)
  if [ "$case" = 20 ]; then args=(.20); fi
  if [ "$case" = fresh ]; then args=(.13 1830512); fi
  "$p" "$d/verify.py" "$d/sensor_rate.json" "${args[@]}" > "$d/sensor_rate_${case}.tmp"
  mv "$d/sensor_rate_${case}.tmp" "$d/sensor_rate_${case}.csv"
done
