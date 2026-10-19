# K1 教学示例接入方案

日期：2026-10-19。当前状态：代码与数据审查完成，已建立工作分支；本文是实施方案，尚未修改训练代码或验证策略收敛。

## 1. 基线与目标

- 工作目录：`/Users/lcs/Code/booster_lab_course_k1`
- 工作分支：`codex/course-k1-example`
- 上游：`git@github.com:humanoid-robot-2026/booster_lab.git`
- 起点：`main@3adfd2861644a6f17c07d6bd7ed4cba5683b42b7`
- 目标：与 T1 并列提供 K1 Basic RL 和 AMP 的训练、回放、导出、MuJoCo 评估流程。

保留明确的四个任务入口：

| 机器人 | Basic RL | AMP |
| --- | --- | --- |
| T1 | `t1_walk_rl` | `t1_walk_amp` |
| K1 | `k1_walk_rl` | `k1_walk_amp` |

K1 第一版采用平地速度跟踪，覆盖站立、低速行走及在数据支持范围内的转向。PPO、AMP 的课程结构沿用教学仓库。比赛中的球任务、轨迹规划、温度模型和多判别器扩展不在这一版的接入范围。

## 2. 参考分支的取舍

本地参考仓库：`/Users/lcs/Code/booster_lab`。以下均为本地已有 Git 引用的快照，未把这些分支的静态代码存在等同于训练效果已经复现。

| 参考分支及提交 | 采用的内容 | 注意事项 |
| --- | --- | --- |
| `origin/sandbox/zyf/k1_baseline@9f439fe4` | 20 DoF K1 的关节/末端顺序、AMP 观测、参考动作初始化、现有动作数据 | 当前电机是带内部延时的 `DelayedImplicitActuatorCfg`，同时含课程、地形等研究代码 |
| `origin/sandbox/zyf/k1_zero_cmd@6e822c03` | 零指令行为、站立和奖励配置的对照 | 与 baseline 共享许多结构，不能作为一个独立完成验证的教学实现 |
| `origin/sandbox/wxl/k1_amp_walk@35b028a8` | 同一串联模型、普通隐式 PD 参数，适合构造首版可解释的课程电机配置 | 配置实际指向未提交的 `datasets/k1_amp_3_16/*`；不能直接复制配置运行 |
| `origin/sandbox/lyl/k1_gohome_train@e0f797b5` | 显式列出 policy/AMP 关节顺序、数据检查和错误提示的写法 | 采用另一套 22 仿真关节模型，20 个身体策略动作、头部保持零位；已引入轨迹命令及专用 runner |

选择 **20 DoF、固定头、无腰关节的 `K1_serial`**。zyf baseline 与 wxl 的 `K1_serial.urdf` 和 `K1_serial.xml` 分别具有相同 Git blob，模型本体一致；两者电机配置不同，必须单独选定。第一版建议以 wxl 普通隐式 PD 为教学起点，复用 baseline 的数据接口，并明确这是新的课程配置，需重新训练验证。

不把整个实验分支合并到课程 main：这会连带引入任务无关的 runner、对称增强、球任务或传感器结构，并掩盖课程中 Basic RL 与 AMP 的区别。

## 3. 固定训练与部署接口

以下为关闭 height scan/camera 时的接口；历史均为 10 帧，动作是相对默认关节姿态的位置偏移。

| 项目 | T1 Basic RL | T1 AMP | K1 Basic RL | K1 AMP |
| --- | ---: | ---: | ---: | ---: |
| 策略动作数 | 21 | 21 | 20 | 20 |
| actor 单帧 | 74 | 72 | 71 | 69 |
| actor 历史输入 | 740 | 720 | 710 | 690 |
| critic 单帧 | 79 | 77 | 76 | 74 |
| critic 历史输入 | 790 | 770 | 760 | 740 |
| 判别器单帧 | 不使用 | 60 | 不使用 | 58 |

K1 的 69 维观测为：角速度 3 + 重力方向 3 + 速度命令 3 + 关节位置 20 + 关节速度 20 + 上次动作 20。Basic RL 再加入 gait clock 的 cos/sin 2 维。critic 加本体线速度 3 和双足接触 2。

两种 K1 任务统一使用 `dt=0.005`、`decimation=4`，即 200 Hz 物理步、50 Hz 控制步，`action_scale=0.25`。K1 policy 的 joint velocity 缩放建议沿用参考分支的 0.1；T1 的现有缩放保持原值。该缩放要同步进入两个 MuJoCo 入口。

明确区分三种顺序：Isaac 策略顺序、AMP 数据顺序、MuJoCo 关节/执行器顺序。用关节名建立映射，并检查排列及其逆；不要用“少一个腰，所以删除一个下标”推导。

K1 AMP 的关节块固定为：左臂 4、右臂 4、左腿 6、右腿 6。

## 4. 文件级改动

### 4.1 模型、机器人元数据与电机参数

新增：

```text
legged_lab/assets/booster_k1/__init__.py
legged_lab/assets/booster_k1/booster.py
legged_lab/assets/booster_k1/K1_serial.urdf
legged_lab/assets/booster_k1/K1_serial.xml
legged_lab/assets/booster_k1/meshes/<实际被引用的 23 个 STL>
legged_lab/robot_specs/__init__.py
legged_lab/robot_specs/k1.py
```

最小模型资源约 12 MB，无需携带 leg-only、arm-only、Genesis、K1Air 或旧 mesh 变体。记录来源分支和完整提交，避免以后无法追溯模型版本。

`robot_specs/k1.py` 只含不依赖 Isaac Lab 的关节名、姿态、电机与观测参数，供资产配置和两个部署入口共同使用。保证 macOS MuJoCo 流程无需导入 Isaac Lab。不要直接复制实验资产文件顶层的 `PaceDCMotorCfg` / 自定义执行器导入。

K1 的具体差异：

- 肩 pitch 名称为 `ALeft_Shoulder_Pitch`、`ARight_Shoulder_Pitch`。
- 无 `Waist`，对应索引应为空；不要调用一个必定不匹配的关节查询。
- 脚 body 为 `left_foot_link`、`right_foot_link`。
- AMP 手末端采用 `left_hand_end_ball`、`right_hand_end_ball`，本地额外偏移为零。
- `merge_fixed_joints=False` 需要保留这些固定末端 body。
- 默认初始 root z 为 0.6；这是释放仿真时的初始位置，不能当作稳定站立目标高度。

### 4.2 Basic RL

新增 `legged_lab/envs/booster/k1_rl_cfg.py` 和 `k1_rl_env.py`。

基于教学版 T1 Basic RL 的 PPO、gait clock 和常规仿真步骤接入 K1；把现有环境中机器人专属的索引初始化提取为一个可覆盖的小方法，K1 环境只覆盖这些索引。优先复用仿真循环，避免复制一份 400 多行的循环后两边逐渐不一致；这一轮不做整套环境框架重构。

必须逐项调整：

1. 资产、肩关节名、空 waist、upper-body posture 索引。
2. 所有接触奖励的 body 正则。T1 的 `AL.* / AR.* / Hip.* / Shank.*` 不能直接作为 K1 的匹配规则；逐个表达式检查至少有一个匹配。
3. `base_height` 目标及跌倒终止高度。T1 的目标 0.68 m 不适用；K1 先在 MuJoCo 检查默认姿态落地后的 root 高度，再确定课程目标。参考站立/后退行走数据中位数约 0.535/0.542 m，可作为核对依据，不能直接当作最优值。
4. 足间距、摆脚时序、步频和摆臂幅度按 K1 尺寸设置；当前 `feet_y_distance` 在函数内部写死 0.2 m，应增加带 T1 原值默认参数的目标间距。
5. 电机限力下的 torque/energy/action-rate 等权重作为起点重新检查量级，不原封复制 T1 数值后声称已调好。
6. 入门命令以站立、低速行走为主，先不沿用 T1 的 2 m/s 高速段。
7. 实验目录使用 `logs/k1_walk_rl/`，与 T1 和 K1 AMP 的 checkpoint 分开。

已确认 K1 肩 pitch 与髋 pitch 均为 `(0, 1, 0)` 轴，与 T1 相同，现有 opposite-leg arm-swing 奖励的方向假设可继续使用。仍需在仿真中看动作相位与幅度。

### 4.3 AMP 环境和通用数据读取

新增 `legged_lab/envs/booster/k1_amp_cfg.py` 和 `k1_amp_env.py`，并修改：

```text
rsl_rl/rsl_rl/utils/motion_loader.py
rsl_rl/rsl_rl/runners/amp_on_policy_runner.py
legged_lab/envs/booster/t1_amp_env.py
```

这是本次最重要的共享代码改动。当前教学 loader 在类常量和静态方法中写死 21 关节。参考 K1 loader 虽接收 `joint_size=20`，仍会修改类级常量；不能直接照搬让两个机器人共存。

实现要求：

1. 布局变成实例属性或独立实例 layout 对象；默认仍为 T1 的 21 关节。K1 明确传 20 关节、12 维末端位置。单进程先后创建 T1/K1 loader 时互不污染。
2. 环境用于参考动作初始化的 loader 和 runner 用于判别器训练的 loader 都接收同一布局和缩放配置。
3. 全部切片方法改用实例布局；T1 AMP 中 `AMPLoader.get_joint_pose_batch(...)` 等类调用要同步改成 `self.amp_loader...`，不能只更新构造函数。
4. K1 原始动作帧 77 维：root pose 7 + joint pos 20 + end-effector pos 12 + root velocities 6 + joint vel 20 + end-effector vel 12。判别器使用其中 58 维，参考初始化保留前 65 维。T1 对应为 79/60/67 维。
5. 保存的 root orientation 为 xyzw，写入 Isaac 为 wxyz；root 速度在数据中的 body frame 转为 world frame 后写入。末端位置先变到机器人根坐标系。
6. 参考 K1 的判别器 joint velocity 缩放为 0.1，专家和在线策略两侧同时配置；用于复位的关节速度保持真实物理单位，不能将缩放后的判别器输入拿来复位。
7. `min_normalized_std` 长度改为 20；判别器 58×transition_steps，不能保留 T1 的 60。
8. 保留参考分支的 80% RSI + 20% 默认事件初始化作为首版起点。对 RSI 使用 env origin + 参考 z、忽略片段累计的绝对 x/y，并检查轻微抬高后的脚穿地情况。
9. 没有匹配文件、LFS pointer 未下载、错误帧宽、非有限值、无效四元数、非正采样周期或权重、序列不足以采样 transition 时给出含文件名的明确错误。插值末端必须避免越界。

Basic RL 的配置、环境构造和 runner 不应读取 AMP 文件。注册所有任务时，即使 K1 AMP 数据未安装，T1 和 K1 Basic RL 也必须能启动；不能在模块导入时对缺失 AMP 数据直接报错。

### 4.4 数据是课程交付的一部分

使用固定的 K1 数据目录和清单。建议目录为 `legged_lab/envs/booster/datasets/k1_motion_amp/`，配置只读取筛选后的 `.txt/.json` 文件，环境与 agent 使用同一份文件列表。

已有候选的实测统计：

| 文件 | 原始大小 | 帧数 | 时长 | root z 中位数 |
| --- | ---: | ---: | ---: | ---: |
| `Stand-04.txt` | 78,709 B | 107 | 2.12 s | 0.5353 m |
| `ZL_MS_0.2_001_0530_1455_walk.scale_reversed.txt` | 680,596 B | 925 | 7.70 s | 0.5416 m |
| `YDZQ_TB_002_3240_3870_step_in_place.txt` | 463,703 B | 630 | 5.24 s | 0.6331 m |
| `PB_KS_2.1_BD_002_1010_1530_run.txt` | 382,406 B | 520 | 4.33 s | 0.5015 m |
| `YDZQ_TB_002-02.txt` | 913,220 B | 1,245 | 24.88 s | 未作为高度目标依据 |

这些文件均为 JSON 内容、77 维一帧。存在不同采样周期（0.02 s 和 1/120 s），loader 必须按 `FrameDuration` 插值。进一步通过 URDF 正向运动学、root quaternion 和脚 STL 的最低点做了离线检查：

- `Stand-04.txt` 的脚底最低点中位约 1.6 mm，无硬关节位置/配置速度限位越界，可作为站立候选。
- `YDZQ_TB_002-02.txt` 实际包含双向原地转向，脚底最低点 P5/中位/P95 约 -2.0/1.3/4.9 mm，无位置/配置速度越界，可作为转向候选；文件名本身看不出这一语义。
- `step_in_place` 片段脚底最低点中位约 99.5 mm，所有 630 帧都离地，存在明显的整体高度偏移。其末端相对位置与 FK 一致，但世界高度不合适，未经明确修正不用于 RSI。
- 文件名中的 `0.2` 不代表该片段的真实运动速度。`...scale_reversed.txt` 的 root 局部 vx 中位约 -1.01 m/s，主要是后退；30 个关节样本超过硬位置限位，踝 pitch 最大约 0.0116 rad，并有少量速度越界。另一个 `_M_...reversed` 文件约 -0.74 m/s，同样不适合当作低速正向示范。
- `ZL_MS_001-01.txt` 的 vx 中位约 +0.92 m/s，但约 23% 帧的最低脚底穿地超过 2 cm，不宜不经处理直接作为 RSI 数据。
- 侧向片段确实存在，但部分最低脚底高度约 2–4 cm，仍需落地一致性检查。
- 跑步片段不是首版低速课程的必要输入。部分跑步文件不同名但 Git blob 相同，应去重，防止采样权重被重复放大。

因此，**当前最干净的站立+双向转向候选，并不足以支持“站立+低速前进”这一完整课程目标**。实施时必须补选或生成合格的正向低速数据，再加入最终清单。不能只按文件名挑三四个片段，配置一个空路径后把 AMP 视为完成。

一个可继续处理的最小集合是 `Stand-04.txt` + `ZL_MS_001-01.txt` + `YDZQ_TB_002-02.txt`，共 1,741 帧、约 1.22 MiB。正向片段需要先修正接地、复核速度并物理回放。上述速度越界统计按 zyf baseline 的配置限值计算；选用 wxl 电机配置后还要重新按其限值检查。

交付时选定少量合格站立/行走/转向片段，记录来源 commit、校验和、关节及末端顺序、采样频率、权重和适用命令范围。可将小型集合随示例交付，或者提供固定版本的一步下载脚本和自检；不能只有一个空 glob 路径。

建议新增 `legged_lab/scripts/dataset/prepare_k1_amp.py` 和独立的数据 manifest，执行解码/去重、关节顺序与 FK 末端检查、物理限位与接地检查，并输出报告。需要修正 root 高度的片段必须保留原件、记录显式转换参数及输出校验和；不静默截断关节角或任意改高度。上面的毫米级统计用于筛选，仍需实际可视化和 Isaac RSI 验证。

当前 `.gitignore` 忽略整个 datasets 目录，但已有部分 T1 数据是历史 tracked 文件，仍会随 Git 存在；不要据 `.gitignore` 断言所有数据都不在仓库。若提交新的小型数据集，需精确添加 ignore 例外并统一 `.gitattributes`；当前 `datasets/*.txt` 规则不匹配子目录。

### 4.5 MuJoCo、导出、注册和文档

修改：

```text
legged_lab/scripts/sim2sim_rl.py
legged_lab/scripts/sim2sim.py
legged_lab/envs/__init__.py
README.md
```

- Basic RL 部署增加 `--robot_type {t1,k1}`，默认保留 T1；K1 为 71×10 输入。
- AMP 部署修复已有 K1 preset，使用 69×10 输入和 0.1 关节速度缩放。
- 两个脚本共用 K1 物理配置、关节映射和默认姿态，模型路径从仓库根推导，支持从其他工作目录启动。
- 加明确的策略输入/动作维度检查，避免 710 输入的 Basic RL 和 690 输入的 AMP checkpoint 混用。
- 检查 MuJoCo 实际关节、actuator transmission 顺序及数量，按关节名写入物理参数。
- `save_model.py` 已按 checkpoint 推断 actor 输入维度，已有 20 动作 K1 preset；先复用并验证，无需新增一份导出器。
- 通过 registry 注册 K1 两个任务。现有 `train.py`、`play.py` 及 PPO/AMP 算法本体原则上无需新增机器人专用分支。
- README 提供四任务对照、K1 数据准备、训练/回放/导出/MuJoCo 的完整命令，注明 macOS viewer 使用 `mjpython`。

现存 XML 与 wxl 训练电机参数有实质差异：

| 参数 | 训练配置 | 旧 XML 或部署 preset |
| --- | ---: | ---: |
| 踝 kp | 65 | preset 50 |
| 膝 armature | 0.0478125 | XML 0.095625 |
| 踝 armature | 0.0282528 | XML 0.0565 |
| hip roll effort | 20 | XML 40 |
| hip yaw effort | 15 | XML 25 |
| knee effort | 35 | XML 45 |
| ankle pitch effort | 24 | XML 20 |
| ankle roll effort | 15 | XML 20 |

部署时必须真正把选定的参数应用到 MuJoCo，包括 XML 自带的 actuator 限力；只在 Python 中把 torque clip 上限调高，仍可能被 XML 更低的限值截断。检查 armature、阻尼、限力及控制频率，并记录 Isaac 与 MuJoCo 在执行器实现上的差别。

## 5. 实施顺序与验收

建议分成三个可独立审查的实现提交：

1. K1 最小资产/元数据 + Basic RL 环境、注册、MuJoCo，完成无数据集 smoke run。
2. 实例化 AMP 布局 + K1 AMP/RSI + 筛选数据 + T1 兼容性检查。
3. 完整 README、CPU 测试、训练及部署结果记录，整理为可供学生复现的示例。

CPU 检查应覆盖实际容易出错的接口，而非只检查字符串是否存在：

- K1 模型全部 mesh 可解析，20 活动关节及关节名与 policy/AMP 排列一致。
- 训练和 MuJoCo 的姿态、PD、armature、限力、频率及 obs 速度缩放一致。
- Basic RL/AMP 输入各为 710/690，历史顺序、时钟和动作映射正确。
- T1/K1 loader 在同一进程中分别得到 60/58 维，创建顺序不改变结果。
- 专家与策略 AMP 末端顺序、速度缩放一致；RSI 仍用未缩放物理速度。
- 帧插值边界、空数据集/坏数据错误信息和按名称的映射 round-trip。
- 全部既有 `tests/test_t1_rl.py` 回归通过。

Linux + NVIDIA + Isaac Lab 环境中的验收命令草案：

```bash
python legged_lab/scripts/train.py --task=k1_walk_rl --headless --logger=tensorboard --num_envs=64 --max_iterations=10
python legged_lab/scripts/train.py --task=k1_walk_amp --headless --logger=tensorboard --num_envs=64 --max_iterations=10
```

这只能验证两条训练链路能运行和保存 checkpoint。还需更长训练检查站立、前后低速走、转向、零命令停止、跌倒复位及 MuJoCo 迁移，才可以把示例描述为已学会稳定行走。旧 K1 checkpoint 可用于对照，不能直接当作新 Basic RL 的 710 维策略使用。

当前未执行训练或策略回放。文中的尺寸、顺序、分支关系和候选数据统计来自 Git 源码、模型 XML/URDF、动作 JSON 及离线正向运动学审查。
