# Go2 新版登阶策略改动与参考来源

本文中的“新版”指对比视频右侧的 Go2 高台阶融合控制器，“原版”指左侧的官方 PGTT 单策略 `policy_go2_pgtt_level03_run0`。新版沿用 PGTT 的 99 点高程图、相位输入和 12 关节动作接口。主要改动是用登阶课程重训策略，根据实测阶高融合动作，并按机身姿态和步态相位修正关节目标。视频中的对比来自 MuJoCo。[对比视频](videos/Go2_PGTT_vs_latest.mp4) · [新版配置](../phase_guided_terrain_traversal/policies/go2_stair_ascent_high.json)

## 一个台阶怎样影响下一步动作

1. **读取阶高。** 控制器沿前进方向计算相邻高程点的高度差，在 11×9 网格的每一列取最大上升值，再取九列的中位数。估计阶高在 14.5 cm 以下时使用普通台阶组，从 14.5 到 18 cm 逐渐增加高台阶组的动作占比，达到 18 cm 时完全采用高台阶组。例如 16.25 cm 时两组各占一半。[阶高估计与分组](../phase_guided_terrain_traversal/deploy/riser_policy.py)
2. **组内生成动作。** 每组的三个 PPO 网络都预测全身 12 个关节动作。正常地图配置下，组内按下表顺序约以 48%、34%、18% 加权。控制器还对左右镜像观测推理，把动作映射回原腿序后与原始观测的动作融合。[动作融合](../phase_guided_terrain_traversal/deploy/ascent_actor.py)
3. **调整步态。** 机身横滚、俯仰、角速度和各腿的摆动相位参与调整足间距和屈伸动作。另一条规则根据前后相邻点的最大上升值调整大腿和小腿动作幅度，6 cm 以内增益为 1，从 6 到 13 cm 逐步增加。因而即使始终使用普通台阶组，1–13 cm 的动作也会随地形改变。正常地图下控制相位以约 2.52 Hz 推进。[动作幅度换算](../phase_guided_terrain_traversal/deploy/sagittal_gain.py) · [相位与姿态反馈](../phase_guided_terrain_traversal/deploy/ascent_actor.py)

## 为什么配置引用五份权重

普通组依次使用下表第 1、2、3 份，高台阶组使用第 1、4、5 份。两组共享第 1 份。五份文件来自不同训练条件，组合依据是本项目的 MuJoCo 对照。现有结果验证了整套组合，尚缺少逐份移除权重的对照来量化每份的独立贡献。

| 权重 | 训练来源与用途 |
|---|---|
| 1. `policy_ascent_range_ft13` | 从官方 level13/run0 在混合登阶课程上微调，训练时允许矢状面动作增益达到 1.5。两组共用。[训练脚本](experiments/ascent_range/run.sh) |
| 2. `policy_paired_s1_g1.5` | 相同起始权重与课程，更换为随机种子 1，保留 1.5 倍动作增益。[配对训练](experiments/paired_seeds/run.sh) |
| 3. `policy_focus15` | 从第 1 份继续训练，课程聚焦 15 cm 附近的登阶动作。[高度课程](experiments/height_curriculum/run.sh) |
| 4. `policy_robust13_clean` | 从第 1 份继续训练，使用正常高程图，在奖励中加入对横滚和横滚角速度的惩罚。[训练脚本](experiments/robust13_ppo/run.sh) |
| 5. `policy_robust13_map` | 与第 4 份采用相同初始权重和姿态稳定目标，训练时模拟 10 Hz 地图更新及 3×3 区域保留旧值。[地图扰动](../phase_guided_terrain_traversal/robots/sensor_stress.py) |

## 原版与新版的输入输出

每份网络的输入都是 153 个数，依次为角速度 3、重力方向 3、关节位置偏差 12、关节速度 12、四腿相位的余弦和正弦 8、高程点 99、步频 1、上一动作 12 和速度指令 3。每份网络输出 12 个动作，控制器最终下发 12 个关节位置目标。区别在于输入数值的预处理，以及动作到位置目标的换算。[原版真机入口](../phase_guided_terrain_traversal/deploy/deploy_real.py) · [MuJoCo 观测构造](../phase_guided_terrain_traversal/deploy/check_go2_stairs.py)

| 项目 | 原版 PGTT | 新版视频中的正常地图配置 |
|---|---|---|
| 外部前进指令 | 直接送入网络 | 随前方上升高度补偿。外部给 0.2 m/s，普通组看到 13 cm 上升时，网络收到约 0.373 |
| 高程值 | 相对地图最低点高 10 cm 的点，在原版真机入口传入 0.15，在视频左侧的仿真入口传入 0.10 | 普通组先减去地图最低值，再乘约 0.794，同一个点传入约 0.079 |
| 步频 | 2 Hz | 约 2.52 Hz |
| 关节目标 | 默认关节角加上缩放后的单网络动作 | 默认关节角加上经过融合、姿态修正和按地形缩放的动作 |

所以视频中相同的 `vx=0.2` 表示操作者给了相同指令。登顶时间比较的是整套控制器的表现。原真机命令 `--method pgtt --level level03 --run 0` 仍加载官方单权重。单独测试已知 20 ms 电机延迟时，新版还可使用仿真基座里程计和已排队的关节目标预测一个控制周期。视频采用正常电机工况。[融合参数](../phase_guided_terrain_traversal/policies/go2_stair_ascent_high.json) · [延迟补偿实现](../phase_guided_terrain_traversal/deploy/predictive_drive.py)

## 参考了哪些内容

下表的文献线索来自用户提供的原方案。引用关系按项目中的具体实现和实验记录说明。[原始方案及文献链接](../PGTT-Go2多地形策略改进方案.md)

| 来源 | 借鉴内容 | 在本项目中的落点 |
|---|---|---|
| [PGTT 原仓库](https://github.com/NtagkasAlex/phase_guided_terrain_traversal) | PPO 训练、步态相位、局部高程图和关节动作头 | 构成新版各网络的基础。项目还修正了 11 行、9 列网格需分别计算行列中心的问题，用于训练时的每腿地形统计。[象限代码](../phase_guided_terrain_traversal/robots/terrain_quadrants.py) |
| [Bellegarda 与 Ijspeert](https://arxiv.org/html/2611.25958) | 原方案借鉴按地形调节摆腿风格与净空的思路 | 在训练实验中，沿各脚预计摆动路径查询地形，并在摆动开始时锁定参考。最近一轮使用该奖励训练的六份单策略在 20 cm 合计 0/288，保留为对照实验。[摆腿参考](../phase_guided_terrain_traversal/robots/swing_path.py) · [训练记录](experiments/high_swing_map/) |
| [Wu 等人的 MoE](https://arxiv.org/html/2602.00678) | 用观测历史给多个专家的特征分配权重 | 实验比较了历史 MLP 与三专家特征融合网络，学生模型在固定起点测试中落后于教师。视频采用上文的阶高规则与动作加权。[学生模型](../phase_guided_terrain_traversal/deploy/history_student.py) · [对照结果](experiments/history_students/results.csv) |
| [RoboGauge](https://robogauge.github.io/) | 按地形难度、速度和扰动分场景评估 | 项目自建 MuJoCo 直梯，固定布局，对正常输入、地图退化、IMU 漂移、电机延迟分别计数。下列数值属于本项目测试。[评估脚本](experiments/history_students/check_riser.py) |

五份权重的具体组合、14.5–18 cm 过渡区间、左右镜像动作融合和速度补偿系数均取自本项目的实现与配置。地图退化幅度属于仿真假设，真机录包标定仍待完成。[配置](../phase_guided_terrain_traversal/policies/go2_stair_ascent_high.json) · [实验日志](进度改进与问题日志.md)

## 实测范围

- **与官方 level03/run0 同起点、同外部指令。** 在视频的六级直梯、正常输入、0.2 m/s 指令下，原版在 13 cm 和 20 cm 均于 12 秒超时，新版分别用 7.32 秒和 9.70 秒登顶。[并排视频](videos/Go2_PGTT_vs_latest.mp4)
- **不同阶高。** 每个整数阶高测三个起点，同一跑次的六级等高。0.2 m/s 下，7–13 cm 共 21/21 在 12 秒内通过。1–6 cm 共 18/18 在 12 秒时超时，延长限时后全部通过，用时 12.51–15.55 秒。[逐级测试](experiments/history_students/riser_1to13_v02.csv) · [延时复测](experiments/history_students/riser_1to6_v02_24s.csv)
- **不同布局与单项扰动。** 0.6 m/s 下，两组共 102 个布局，各测四种工况，新版在 13 cm 通过 408/408，在 20 cm 通过 194/408。20 cm 且地图退化时仅通过 15/102。这些数据的适用范围是仿真六级直梯，真机和同一段内各级高度交替变化的楼梯仍待验证。[第一组](experiments/history_students/riser.csv) · [第二组](experiments/history_students/riser_fresh.csv)
