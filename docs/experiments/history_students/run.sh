#!/bin/bash
set -eu
cd /data/Neu/ZhangXingMing_2500963/Pgtt/phase_guided_terrain_traversal
exec /data/Neu/.conda/envs/unitree-mjlab-120/bin/python -u ../docs/experiments/history_students/run.py > ../docs/experiments/history_students/train.log 2>&1
