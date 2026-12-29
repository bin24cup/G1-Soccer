# 从一次进攻读懂 G1 Soccer

[返回中文首页](../README_CN.md) · [资源清单](assets.md) · [训练参数](training.md)

## 一次按键如何变成动作

运行 `python scripts/play.py --task soccer`，按空格开始。[试玩入口](../scripts/play.py)选择场景和设备，[交互界面](../src/g1_soccer/visualization/dribble.py)读取按键和镜头方向，[SoccerCourse](../src/g1_soccer/controllers/course.py)决定当前由哪个策略输出关节目标。每隔 20 ms 计算一次动作，MuJoCo Warp 按 2 ms 步长推进十次。策略切换时沿用当前关节姿态、速度和球的状态。

| 操作 | 代码中的执行过程 | 建议先读 |
| --- | --- | --- |
| WASD 行走 | 控制器把相对镜头的方向转成速度和航向指令。行走策略也负责自动靠球和落地后的恢复。 | [行走推理](../src/g1_soccer/policies/walk/runtime.py) |
| Q 带球 | 在行走状态按 Q，行走策略继续靠球。交接时传递上一拍的关节目标和动作，逐渐放开上身控制，减轻手臂突跳。 | [策略交接](../src/g1_soccer/controllers/handoff.py)和[精细控球](../src/g1_soccer/controllers/precision_drive.py) |
| Shift 加速 | 普通策略使用 252 维输入。加速分支增加一维冲刺比例。混合比例为零时使用普通策略，试玩上限为 0.85，转弯时降低。这个比例表示两个策略的混合程度，不代表球速提升 85%。 | [加速分支](../src/g1_soccer/controllers/sprint.py) |
| E 射门 | 先检查球是否在门线前、射门路径是否被桩阻挡。必要时先减速，再调整站位、触球、随摆和恢复。金线标记建议射门距离，控制器允许在区外发起射门。 | [request 与 enter_shot_setup](../src/g1_soccer/controllers/course.py) |
| R 庆祝 | 射门期间按 R 会记下请求。恢复后准备起跳，跟踪后空翻参考，再由行走策略接管落地。缺少本地参考时禁用该动作。 | [动作跟踪](../src/g1_soccer/policies/motion/runtime.py) |

## 四个策略分别学什么

| 训练入口 | 优化目标和输入 |
| --- | --- |
| [walk](../src/g1_soccer/training/walk/train.py) | 用 MJLab 的 PPO 学习平地速度跟踪。Actor 看 99 维观测，Critic 看 111 维，输出 29 路关节动作。无需真人动作数据。 |
| [dribble](../src/g1_soccer/training/dribble/interactive_train.py) | 从 246 维方向策略扩展到 252 维。PPO 学习控球、转向和停车。AMP 判别器比较十帧动作窗口，每帧 210 维。风格奖励系数为 0.30，急转和停车时减弱。 |
| [shoot](../src/g1_soccer/training/shoot/screened_train.py) | 248 维 Actor 学习支撑、摆腿触球和恢复。训练采用 70% 任务奖励和 30% 风格奖励，并按动作阶段调节。判别器读取一对相邻关节状态，共 116 维。 |
| [motion](../src/g1_soccer/training/motion/train.py) | SuperMimic 用仿真转移学习世界模型，再用模型预测未来状态来优化动作。策略读取 930 维历史和 689 维目标，其中包括未来十帧和锚点信息。 |

**为什么带球和射门可以脱离示范运行，后空翻却还要一个文件？** AMP 在训练时用判别器为动作打分，策略可以选择自己的触球时机。推理时无需读取真人样本。后空翻策略每拍都需要知道接下来要跟踪的动作，所以只有权重还无法指定要翻哪一段。

## 数据如何进入训练

1. 根据[数据准备说明](datasets.md)取得本地 eNSD。按[筛选清单](../configs/training/ensd_sources.json)核对动作编号和原文件，使用[逆运动学](../src/g1_soccer/data/retarget.py)求解 G1 关节动作，再[构造特征](../src/g1_soccer/data/ensd.py)。沿用历史实验的 120 Hz 源帧率假设，重采样到 50 Hz。源帧率仍需独立确认。
2. 带球得到 1,086 个十帧窗口，射门得到 197 对相邻状态。足球由仿真中的接触推动。带球训练还需走跑参考和项目内部的方向初始权重，详见[输入清单](../configs/train_assets.json)。
3. 后空翻用[本地转换脚本](../scripts/prepare_backflip.py)将授权取得的 G1 CSV 转成 348 帧。单条动作可供试玩和接口检查。历史训练使用 96 条动作，第二阶段还需完整的基础训练检查点。

## 如何验证一次修改

先执行 `python scripts/train.py --task walk --check` 检查训练环境。其他任务将 walk 换成 dribble、shoot 或 motion，按上文备齐输入。`--check` 仅做 CPU 检查。训练参数在 [configs/training](../configs/training)，训练结果写入 `runs/training/`。发布的[模型清单](../weights/manifest.yaml)把权重与观测缩放、关节顺序和解码参数配对。更换训练产物时需核对这些接口。

修改控制器后用 `python scripts/evaluate.py --task soccer` 跑[固定开局](../src/g1_soccer/evaluation/rollout.py)，查看 `runs/evaluation/soccer.json` 中的 `shot_result` 和 `last_result`。前者记录射门，后者会随庆祝动作更新。再用 `python scripts/record.py --task soccer` 检查衔接画面。固定开局便于前后对照，泛化能力仍需在多个随机开局下单独统计。
