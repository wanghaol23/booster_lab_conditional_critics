# K1 教学示例：以现有实现复用为主的接入方案

2026-10-19 更新。已建立分支 `codex/course-k1-example`，基于教学仓库 `main@3adfd286`。目前只提交方案，尚未修改训练代码或运行训练。

## 1. 收缩后的结论

这次应做“现成 K1 AMP 迁入 + 现成 T1 Basic RL 适配”。前一版提出的新 `robot_specs`、环境公共层重构、独立数据准备管线，都不是增加这两个教学示例的前提。

保留四个入口：`t1_walk_rl`、`t1_walk_amp`、`k1_walk_rl`、`k1_walk_amp`。K1 使用已有的 20 DoF 串联模型，不引入另一套 22 仿真关节的轨迹跟踪系统。

本地仓库 `/Users/lcs/Code/booster_lab` 已有足够代码，可以按文件迁移。尤其是 `origin/sandbox/zyf/k1@2e95cef5d77de67e972e030e9f59f5e056c5600f`：

- `k1_walk_env.py` 为 529 行，与教学 `T1AMPEnv` 具有同样的 14 个方法，主要差别是机器人索引及少量训练行为。
- `k1_walk_cfg.py` 为 322 行，使用现有场景、速度命令、事件随机化和原生 PPO/AMP 配置。
- 资产的 `K1_CFG` 使用原生 `ImplicitActuatorCfg`，不依赖自定义执行器。
- 该版本没有后来的 curriculum、thermal、trajectory tracking 等额外模块。

它适合作为最小迁移的代码起点；不据提交名称或历史存在就断言已经复现稳定行走。`zyf/k1_baseline`、`k1_zero_cmd`、`wxl/k1_amp_walk` 仍作为后续训练参数/效果对照，不需要为接入课程连同其研究功能一起搬入。迁移时先保持同一来源的模型、电机与环境配置成套，不拼接不同分支的 PD 设置。

## 2. 可以直接沿用的东西

| 内容 | 复用方式 | 是否需要新实现 |
| --- | --- | --- |
| `train.py`、`play.py` | 继续按 registry 选择环境与 runner | 否 |
| `save_model.py` | 已支持 K1 的 20 动作，按 checkpoint 推断输入维度；与旧 K1 分支文件相同 | 否 |
| task registry | 使用现有注册机制；文件与旧分支相同 | 否，只加两个注册项 |
| 速度 command、场景构建 | `commands_cfg.py`、`velocity_command.py`、`env_utils/scene.py` 与旧分支文件相同 | 否 |
| PPO、AMP PPO、discriminator、normalizer、buffer | 沿用教学版本，维度从环境推断 | 否 |
| K1 URDF、XML、mesh、姿态、电机参数 | 从已有 K1 分支按文件迁入 | 否，做来源记录和参数核对 |
| K1 AMP 的 obs、末端定义、RSI、关节映射 | 复用已有 `k1_walk_env.py` | 否，改教学名称并补当前 runner 接口 |
| K1 AMP 奖励 | 旧配置 21 个奖励项中，20 个函数已在教学仓库实现或从 Isaac 导出 | 基本不用新增 |
| K1 AMP MuJoCo | 教学 `sim2sim.py` 已有 `--robot_type k1`、20 动作、69 维单帧和关节映射 | 不新写脚本，校准参数即可 |
| K1 动作数据可视化 | 旧分支 `scripts/dataset/visualize_data.py` 已支持 `--robot k1/t1` | 迁移现成多机器人版本，保留课程原有 T1 默认值 |
| K1 Basic RL | 复用教学 `t1_rl_env.py/cfg.py` 的 gait、PPO、仿真循环与奖励 | 只做 K1 必需适配 |

奖励里缺少的旧名称 `feet_roll_l2` 不要求重建整个 rewards 文件。教学已有 `feet_roll` 可以承担同一足部 roll 正则用途；迁移配置时改用这个函数并去掉旧函数专用 params，检查数值与权重即可。其余 K1 正则、阈值直接参考原配置。

## 3. 最小文件清单

### 新增或从原仓库迁入

```text
legged_lab/assets/booster_k1/
    __init__.py
    booster.py                # 保留已有 K1_CFG，去掉本例未使用的变体
    K1_serial.urdf
    K1_serial.xml
    meshes/                   # 只带模型引用的 mesh
legged_lab/envs/booster/k1_amp_env.py   # 原 k1_walk_env.py 改教学名称
legged_lab/envs/booster/k1_amp_cfg.py   # 原 k1_walk_cfg.py 改教学名称
legged_lab/envs/booster/k1_rl_env.py    # 教学 Basic RL 的 K1 适配
legged_lab/envs/booster/k1_rl_cfg.py
```

### 对现有文件做局部修改

| 文件 | 必需改动 |
| --- | --- |
| `legged_lab/envs/__init__.py` | 导入并注册 K1 两个任务 |
| `rsl_rl/rsl_rl/utils/motion_loader.py` | 移植原 K1 分支已有的 `joint_size/target_end_size` 参数及索引计算；保留教学 T1 的默认 21 关节 |
| `rsl_rl/rsl_rl/runners/amp_on_policy_runner.py` | 可加两行显式传入当前机器人关节数和末端维度，避免依赖环境先设置布局的隐含顺序；不重写 runner |
| `legged_lab/scripts/sim2sim.py` | K1 obs joint velocity 乘 0.1；核对已有 preset 的电机参数和 XML 限力/armature，不影响 T1 路径 |
| `legged_lab/scripts/sim2sim_rl.py` | 加 `--robot_type` 和 K1 preset；复用已有 K1 映射/姿态，单帧输入改为 71 |
| `legged_lab/scripts/dataset/visualize_data.py` | 迁入已有的多机器人选择功能，供课程直接回放 K1 专家数据 |
| `README.md` | 增加 K1 两阶段训练/回放/导出/Sim2Sim、数据准备和输入差异说明 |
| `.gitignore` / `.gitattributes` | 仅当把选定数据随仓库交付时补精确规则；不作为代码接入的前置重构 |

无需新增机器人配置框架或为本例修改共享 `base_config.py` 的 schema；无需替换 T1 环境、PPO 算法、导出器或场景代码。

## 4. 迁移时真正必须对齐的接口

### AMP：补已有实现之间的差异

1. **终止前 AMP 状态。** 教学 runner 在 reset 后会读取 `terminal_amp_states`，旧 K1 环境还没有这个字段。K1 `step()` 在 `reset(self.reset_env_ids)` 之前补教学环境已有的一行：

   ```python
   self.extras["terminal_amp_states"] = self.get_amp_obs_for_expert_trans()[self.reset_env_ids]
   ```

2. **20 关节 loader。** 复用原 K1 loader 的参数化代码，K1 环境明确传 `joint_size=20,target_end_size=12`，T1 默认保持 21。当前教学脚本一个进程只运行一种 task，原实现的类级布局在这个使用方式下可以工作，不应把支持同进程同时创建不同机器人当作首版前提。若将来需要这个能力，再把布局改为实例属性。

3. **两种速度缩放要区分。** 在所选旧 K1 实现里，actor 的 joint velocity 乘 **0.1**，但判别器 AMP 的 joint velocity **不乘 0.1**；专家 loader 也不缩放这一项。这与教学现有 AMP 数据处理一致，因此无需迁移后期分支额外的 AMP 速度缩放机制。部署 actor 的 0.1 仍必须补上。

4. **模型与数据定义。** 直接保留 K1 已有肩 pitch 的 `A` 前缀、无 `Waist`、`left/right_hand_end_ball`、零手部额外偏移，以及左臂/右臂/左腿/右腿的 AMP 顺序。这些原 K1 环境已经实现，不需要重新推导。保留固定末端 body，不让 URDF 导入合并掉它们。

5. **课程名字和目录。** 环境/配置改为 K1 AMP 命名，实验输出改 `logs/k1_walk_amp/`，动作路径指向已有 `datasets/k1_motion_amp/`。入门场景选平地，用现有配置字段即可；无需把资产里的 K1 地形变体全部搬入。

### Basic RL：主要复用教学 T1 实现

从教学的 `t1_rl_env.py/cfg.py` 适配，而不是把 AMP 环境删去几个函数就称为 Basic RL。复用其中全部 gait clock、PPO、动作/历史缓存、仿真与 reset 流程，只替换：

- `T1_CFG` 为已有 `K1_CFG`。
- 肩 pitch 名称为 `ALeft_Shoulder_Pitch/ARight_Shoulder_Pitch`，waist 索引为空。
- 接触 body 正则改为原 K1 配置已有的表达式。
- 奖励高度、足间距等尺寸相关参数按 K1 设置；T1 的 0.68 m 高度不能沿用。先用已有模型落地检查来确定目标。
- policy joint velocity 缩放与 K1 部署一致，实验输出为 `logs/k1_walk_rl/`。
- 保持 Basic RL 不构造 AMP loader、不读取动作数据。

不用为支持这一个机器人先抽出通用环境类。初次适配优先保留与现有教学文件平行的结构，方便学生对照；发现真实共用需求后再做重构。

### 维度与部署

| 项目 | K1 Basic RL | K1 AMP |
| --- | ---: | ---: |
| 动作 | 20 | 20 |
| actor 单帧 | 71 = 69 + 2 gait clock | 69 |
| actor 十帧历史 | 710 | 690 |
| critic 十帧历史 | 760 | 740 |
| 判别器单帧 | 无 | 58 |

继续使用已有 0.005 s 物理步、4 倍 decimation、0.25 action scale。部署脚本复用已有 joint mapping、默认姿态和 PD 定义，核对训练与 XML 的限力、armature；这属于接口校准，不要求新建共享机器人 spec 层。

## 5. 数据与验证的范围

直接复用原仓库已有 K1 数据和多机器人可视化脚本，记录数据来自哪个提交。先验证现有数据能被 loader 读对、RSI 能写回并运行；不把重新采集、重定向或全量清洗设为接入示例的前置项目。

上一轮对后期 baseline 数据的离线检查发现部分片段有 root 高度偏移、重复文件及文件名与实际速度不一致。这些发现作为数据选用依据保留；它们不能直接套用到所有旧版本数据，也不意味着需要先新建整套处理管线。首版挑选并回放已有合适片段即可，问题片段暂不选入；没有合格正向行走数据时再针对该片段处理，而非扩大成全量数据改造。

最少的验证包括：

1. 资产能加载；20 动作、69/71 维观测和映射正确。
2. 两个 task 分别完成 64 env、10 iteration 的 smoke run 并保存 checkpoint；Basic RL 无数据时也能运行。
3. 沿用导出器，两个模型各进入对应 MuJoCo 入口，验证输入维度、观测缩放及电机参数。
4. T1 既有测试及两个入口正常；不将十次迭代 smoke run 写成已经学会稳定走路。

先把现有训练和部署链路接通，再记录更长训练的行为结果。这一版目标是一个小而完整、来源清楚的 K1 教学增量。
