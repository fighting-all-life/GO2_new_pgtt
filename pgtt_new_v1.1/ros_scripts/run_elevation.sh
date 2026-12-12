#!/bin/bash
set -e

cd "$(dirname -- "${BASH_SOURCE[0]}")/../ros_ws"
colcon build --merge-install --packages-select elevation_mapping grid_map_filter_node heightmap_node
source install/setup.bash

# Go2 provides deskewed points, odometry and the site TF tree.
exec ros2 launch elevation_mapping bio_elevationMapping_launch.py with_heightmap:=true "$@"

