# PGTT-Go2 v1.1｜续训前五权重稳定版

[航向纠偏、速度辅助与实验高程图操作说明](docs/辅助控制与实验高程图.md) · [原五权重与 v1.1 配对评测](docs/五权重原版与v1.1评测.md)

这是 2026-12-12 从 base5 抽出的可独立运行目录。根目录直接包含 `policies`、`deploy`、`go2/xmls`、`evaluation`、`ros_scripts` 和 `ros_ws`。未引入本轮双向楼梯续训权重、GRU、单策略 ONNX 或训练代码。版本依据是既有稳定版，不代表所有地形都已通过验收。

## 快速验证

在本目录执行。当前服务器使用现成的 Python 3.11 环境；新机器可按 [requirements.txt](requirements.txt) 安装仿真依赖。ROS 2 和 Unitree SDK2 是独立的现场依赖。

```bash
cd /data/Neu/ZhangXingMing_2500963/Pgtt/pgtt_new_v1.1
P=/data/Neu/.conda/envs/unitree-mjlab-120/bin/python
sha256sum -c SHA256SUMS
"$P" -m deploy.deploy_new.deploy_real --offline --vx 0.2
"$P" -m deploy.deploy_new.deploy_real --offline --policy_mode ensemble_stable_tuned --vx 0.2
```

离线检查给出平地、13、16、20 cm 四组模拟高程的 12 个目标关节角。输出含渐进启动，不能当成通关结果。默认遥控器，默认关闭速度补偿和航向辅助。

## 权重与控制

[融合配置](policies/new_policies/go2_stair_ascent_high.json) 引用五份 PPO 权重，均已与原文件按 SHA-256 核对。

|权重|作用|
|---|---|
|policy_ascent_range_ft13|两组共用，续训前版本|
|policy_paired_s1_g1.5、policy_focus15|普通组另外两份|
|policy_robust13_clean、policy_robust13_map|高阶组另外两份|

[控制器](deploy/deploy_new/controller.py) 使用 Trot、11×9 高程图、153 维输入和 12 维关节动作，保留镜像推理与 14.5–18 cm 阶高融合过渡。策略 50 Hz，底层控制 200 Hz。默认 `ensemble_stable`：平地 2.2 Hz，登阶按配置（默认约 2.52 Hz），摇杆回中驻足，启动 8 个策略周期、停车 4 个周期，平地加横滚反馈。五点十字中值滤波后高差不足 3.5 cm 视为平地，可能遗漏低门槛。

`--policy_mode ensemble_stable_tuned` 在前向下阶时增加有界俯仰补偿。需要时单独加 `--heading-assist` 启用阶沿及航向纠偏，或 `--speed-assist` 允许速度调整；默认不改动手柄给定速度与方向。原始五权重对照为 `--policy_mode ensemble`，不等同稳定版。

## MuJoCo

```bash
"$P" evaluation/stair_check.py stairs.csv --modes direct direct_tuned --heights 7 13 15 17 20 --angles 0 -15 15 -30 30 -45 45 -90 90 --conditions clean low left right --speeds 0.2 --layouts 41 42 43 --workers 12
"$P" evaluation/ensemble_stability.py flat.csv original direct --workers 4
"$P" -m deploy.drive_go2 --cm 13 --direction up
"$P" -m deploy.drive_go2 --record go2.mp4 --cm 7 --wait 5 --seconds 22 --vx 0.2
```

每次使用新 CSV 文件名。直梯脚本上下行都测，`direct` 对应默认稳定版，`direct_tuned` 对应微调版，脚本中的 `stable`、`tuned` 则会启用两项辅助。四足越过末沿后保持 5 秒、姿态及位移达标才算通过。浏览器驾驶访问 http://127.0.0.1:8765，W/S 前后、A/D 转向、R 复位；可用 `--direction down`、`--tuned`。录制与浏览器需要 OSMesa 或设置可用的 `MUJOCO_GL`。录制用定时速度指令，不执行严格通关判定。

## 真机与高程图

ROS 2 Humble 环境在本目录构建镜像，或在依赖已备齐的主机首次完整构建 `ros_ws` 后运行。使用本站配置的 DDS 网卡和 TF。旧镜像未必包含本目录的代码。

```bash
docker build -t pgtt-go2:v1.1 .
docker run --rm -it --net=host pgtt-go2:v1.1 bash ros_scripts/run_elevation.sh
```

[启动脚本](ros_scripts/run_elevation.sh) 使用 Go2 的 `/utlidar/cloud_deskewed` 和 `/utlidar/robot_odom`。机身 `base_link`、地图 `odom`，要求同一时钟下有点云帧、机身与地图之间的 TF。按有效点云触发融合，按采集时间查位姿，重复、逆序和过期数据会跳过。3 cm 栅格、13 cm 补洞半径（9×9），只补掩膜选中的缺测格。采样网格间隔 10 cm，第 0 行朝前，第 0 列朝左。**默认开启实验感知**，下方参数应返回 `True`；近邻支撑不足时跳过整帧。

```bash
ros2 run tf2_ros tf2_echo odom base_link
ros2 topic hz /elevation_heightmap
ros2 param get /elevation_mapping stair_fusion.enabled
```

在已安装 Unitree SDK2 Python 和 CycloneDDS 的策略环境中，从本目录运行（网卡按现场替换）：

```bash
python -m deploy.deploy_new.deploy_real --network enp3s0
```

此命令连接真机。核实地图持续更新、机身方向和台阶高差，摇杆回中，按终端提示起身；B 开始策略，A 结束。左摇杆控制前后和横移，右摇杆转向。可选 `--record trace.jsonl` 记录诊断。地图实际频率由现场测量，`--map-hz` 是控制器的假定地图更新频率，不是调整雷达发布频率的开关。

## 实验感知与验证边界

Go2 默认启用 C++ CPU 概率更新、最长 2 s 历史、方差随时间增长、突变二次确认、阶沿保护、共模高度漂移限幅、置信度和无支撑缺测拒绝。要回退，停止策略和建图后运行 `bash ros_scripts/run_elevation.sh stair_fusion:=false`。参考 [ETH CuPy](https://github.com/leggedrobotics/elevation_mapping_cupy) 的思路，无 GPU 建图依赖。[配对评测](docs/五权重原版与v1.1评测.md)中默认开启的 D 组地图误差更小，但楼梯严格通过 90/560，低于关闭时的 97/560。合成观测回放不能替代 ROS 实测。

```bash
"$P" evaluation/go2_perception/compare.py replay.csv --layouts 41 --conditions noise --modes old new --workers 4
"$P" evaluation/go2_perception/paths.py paths.csv
```

[96 次安装自检](evaluation/v11_smoke.csv)：布局 41，7/13/17/20 cm、正向/20°/−90°、上下行、干净/左推，0.2 m/s。默认严格通过 12/48，微调版 10/48。另有 [24 次感知冒烟测试](evaluation/perception_smoke.csv)。[既有感知留出数据](evaluation/go2_perception/held_out.csv) 为原实验记录。已核对权重和离线推理、运行 MuJoCo 与短视频录制；打包主机缺少 ROS 2 和 Unitree SDK2，未完成整包 ROS 编译与真机联调。
