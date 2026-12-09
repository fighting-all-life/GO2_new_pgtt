# Go2 新版真机部署流程

本流程使用两个终端。终端一运行 Go2 自带去畸变点云到高程图的已有程序，终端二运行 Unitree SDK2 和新版融合策略。手柄控制前进、横移和转向。已验证权重加载和离线推理，实机通信、电机响应和登阶效果仍待现场验证。

## 准备策略环境

在连接 Go2 的电脑上，使用原版 `deploy.deploy_real` 能正常运行的 Python 环境。新版使用同一套 Unitree SDK2 与 DDS 接口。完整仓库的运行目录为 `phase_guided_terrain_traversal`。若单独使用部署包，可解压 [go2_real_deploy.tar.gz](go2_real_deploy.tar.gz)，在解出的 `go2_real_deploy` 目录执行相同命令。

```bash
git clone https://github.com/fighting-all-life/GO2_new_pgtt.git
cd GO2_new_pgtt/phase_guided_terrain_traversal
python -m deploy.deploy_new.deploy_real --offline
```

应看到 0、0.13、0.16、0.20 四组模拟阶高对应的 12 个关节目标角度。配置及五个权重从 [policies/new_policies](../../phase_guided_terrain_traversal/policies/new_policies/) 读取。离线模式不会请求机器人的控制权。

## 终端一：启动已有的高程图程序

使用现场已配置的 Go2 去畸变点云建图命令，让它持续发布 DDS 话题 `rt/elevation_heightmap`。上游参考实现使用 Point-LIO 和 Gridmap，并给出了 Docker 与 `run_elevation.sh` 的流程。使用自己的建图程序时，两者对接的位置是已经网格化的 PointCloud2。[上游真机部署流程](https://github.com/NtagkasAlex/phase_guided_terrain_traversal#real-hardware-deployment)

确认地图与机身方向一致。网格间距为 0.1 m，11 行 × 9 列，前方为第 0 行，左侧为第 0 列，中心为第 5 行第 4 列（从零计数）。也支持相同行序的 1×99 消息。z 字段应为有限的浮点米值。用已知高度的台阶核查前方相邻格子的高度差，例如 13 cm 应约为 0.13 m。策略端会自行减去全图最低值并进行缩放。

## 终端二：以手柄模式启动

先用 `ip -br addr` 找到连接 Go2 的网卡，以下命令以 `enp3s0` 为例。在策略运行目录执行：

```bash
python -m deploy.deploy_new.deploy_real --network enp3s0
```

1. 让机器人处于可以起身的平坦位置，保持摇杆回中。确认地图持续发布后按 Enter。程序请求低层控制权并订阅 `rt/lowstate`。
2. 新入口收到有效状态和地图后开始起身。上游原版文档安排在站稳后启动建图；新版起身前已有地图检查，因此请先运行终端一。等待终端二显示按 B 启动的提示。
3. 站稳且地图方向正确后按 **B**。左摇杆前后控制前进与后退，左右控制横移，右摇杆左右控制转向。按 **A** 结束策略并进入坐下流程。首次可先在平地观察小幅指令下的响应。
4. 如需按实验方式发送固定指令，在下一次启动时使用下列命令，按 B 后即执行给定速度。

```bash
python -m deploy.deploy_new.deploy_real --network enp3s0 --command_type fixed --vx 0.2 --vy 0 --yaw 0
```

## 频率和异常处理

策略以 50 Hz 推理、200 Hz 发送关节目标。高程图发布频率由终端一决定。新版可选参数 `--map-hz` 表示预期地图更新率，影响步态系数和地图超时阈值。省略时默认 50 Hz。若现场测得地图为 10 Hz，可在启动命令后加 `--map-hz 10`。

若起身前一直等待，核实网卡、低层状态消息、高程话题、消息尺寸和 z 字段。开始动作后，状态超过 0.1 秒未更新，或地图超过 0.25 秒与三个地图周期中的较大值未更新，程序会进入坐下流程。恢复消息流并查明原因后再启动。若仍加载 level03/run0，请检查启动模块是否为 `deploy.deploy_new.deploy_real`。[新版真机入口](../../phase_guided_terrain_traversal/deploy/deploy_new/deploy_real.py) · [原版真机入口](https://github.com/NtagkasAlex/phase_guided_terrain_traversal/blob/main/deploy/deploy_real.py)
