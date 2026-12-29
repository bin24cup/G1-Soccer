# G1 Soccer 四策略足球机器人

[English](README.md) · [安装](docs/installation.md) · [控制与衔接](docs/architecture.md) · [训练](docs/training.md) · [数据来源](docs/datasets.md)

在同一片 MuJoCo 球场中，控制宇树 G1 接近足球、带球绕过十根障碍桩、射门并后空翻庆祝。切换策略时保留机器人和足球的物理状态。

![一次仿真进攻的四个片段](docs/media/play.webp)

视频展示研究版四策略的一次连续仿真，使用仿真真值，尚未完成真机验证。后空翻参考动作来自 Bones Studio。

Training data includes [Motion Data by Bones Studio](https://bones.studio/). Use of the underlying dataset is subject to the [BONES Motion Capture Dataset License Agreement](https://huggingface.co/datasets/bones-studio/seed/blob/main/LICENSE.md).

## 启动

**[v1 私有版](https://github.com/bin24cup/G1-Soccer/releases/tag/v1) 集中提供四项策略权重，不附数据集。** 安装后可以直接行走、带球、加速和射门。视频中的后空翻还需在本地准备一条参考动作。缺少这条动作时，其他功能照常运行。

需要 Linux x86-64、Python 3.12、Git、[GitHub CLI](https://cli.github.com/)、[uv](https://docs.astral.sh/uv/) 和图形桌面。已登录 GitHub CLI 可跳过第一行。已有对应源码可从项目根目录执行安装脚本。

```bash
gh auth login
gh repo clone bin24cup/G1-Soccer -- --branch v1 --depth 1
cd G1-Soccer
bash scripts/setup.sh
source .venv/bin/activate
python scripts/download_assets.py
python scripts/play.py --task soccer
```

按空格开始。默认使用 CPU，首次运行需要编译 Warp 内核。有兼容的 NVIDIA GPU 时，可在试玩命令末尾加 `--device cuda:0`。

| 操作 | 功能 |
| --- | --- |
| 空格 | 开始或暂停 |
| WASD、鼠标拖动 | 相对镜头行走或控制带球方向、转动镜头 |
| Q | 自动靠球并进入带球 |
| Shift + WASD | 带球加速 |
| E | 自动调整站位、射门、恢复。金线是建议区域 |
| R | 后空翻庆祝，需要本地参考动作 |
| Tab、F | 切换鼠标捕获、镜头回正 |
| Backspace、Esc | 重置场景、退出 |

## 数据来源和权重

| 策略 | 已包含的模型 | 训练时使用的资源 | 试玩所需外部数据 |
| --- | --- | --- | --- |
| 行走 | PPO 第 1,300 轮 | 仿真速度指令 | 无 |
| 带球及加速 | 普通带球第 750 轮、加速第 3,750 轮 | [DribbleAMP](https://github.com/ErykHalicki/DribbleAMP) 的 G1 第二阶段模型及走跑参考、[eNSD](https://github.com/LMD-datasets/Expert-NoviceSoccerDataset) 真人带球动作 | 无 |
| 射门 | PPO + AMP 第 500 轮 | eNSD 真人射门动作 | 无 |
| 后空翻 | SuperMimic 第 36,600 轮及配套解码参数 | [BONES-SEED](https://huggingface.co/datasets/bones-studio/seed) 动作库 | 一条 G1 后空翻 CSV |

AMP 训练使用 1,086 个带球窗口和 197 对射门状态。试玩直接运行策略，不读取这些训练样本。SuperMimic 在每个控制周期读取未来参考动作，因此后空翻需要额外的动作文件。

### 可选的后空翻

符合[官方协议](https://bones.studio/info/seed-license)的用户请自行从 [BONES-SEED](https://huggingface.co/datasets/bones-studio/seed) 获取 `g1/csv/230531/flip_360_001__A415.csv`。将下面的示例路径替换为本机 CSV 路径。转换在本地完成，生成 348 帧、50 Hz 的参考动作。重新启动后按 R 使用。

```bash
python scripts/prepare_backflip.py --input /path/to/flip_360_001__A415.csv
python scripts/play.py --task soccer
```

**使用范围**　这是作者的私有课程项目存档。数据来源说明不授予第三方模型或数据的再分发权。带球权重经过上游模型微调，尚未确认公开再分发许可。公开仓库或与他人共享前，还需核实 BONES-SEED 的使用资格以及权重和演示画面的发布条件。参见[资源清单](docs/assets.md)与[第三方声明](THIRD_PARTY_NOTICES.md)。

## 验证与训练

```bash
python scripts/evaluate.py --task soccer
python -m pytest -q
```

固定开局的评估结果写入 `runs/evaluation/soccer.json`。查看 `shot_result` 判断是否进球，查看 `last_result` 判断最终动作结果。未安装参考动作时，评估以射门恢复结束。录制可用 `python scripts/record.py --task soccer`。

## 代码怎么读

从 [试玩入口](scripts/play.py) 进入[交互界面](src/g1_soccer/visualization/dribble.py)，再看[控制器](src/g1_soccer/controllers/course.py)如何把按键交给不同策略。四个策略共享一套物理状态，控制周期为 20 毫秒。[中文代码导读](docs/code_guide_CN.md)按一次进攻的顺序解释策略衔接、训练方法和评估结果。

[统一训练入口](scripts/train.py)支持四个任务。建议先用行走检查本地环境，无需下载模型和示范动作。

```bash
python scripts/train.py --task walk --check
```

带球和射门使用 PPO + AMP，可用[转换工具](scripts/prepare_ensd.py)从本地 eNSD 重建训练样本。带球还需要项目中间权重和走跑参考。后空翻用 SuperMimic 跟踪动作。详见[数据准备](docs/datasets.md)和[训练参数](docs/training.md)。权重包供推理使用，未包含完整续训状态、姿态微调和 Shift 分支的独立训练流程。

## 特别说明

G1 Soccer 是作者在一门强化学习课程中完成的大作业。围绕一次完整的足球进攻，作者搭建了从动作数据准备、策略训练到仿真评估的流程，并在文档中介绍了各项技能的学习方法。从示范数据的筛选到不同策略之间的衔接，每个环节都还有改进空间。

欢迎大家把这个项目作为机器人强化学习仿真的入门练习，从感兴趣的环节入手，尝试自己的想法。**第一个实验可以从试玩开始，无需重新训练。**

### 可以继续探索的方向

- **补充动作数据。** 加入急停、变向、左右脚交替触球和移动中射门的真人示范，观察不同参考动作如何影响 G1 的步幅、摆腿节奏和身体姿态。
- **改进奖励设计。** 调整任务奖励与 AMP 风格奖励的权重，在相同开局下比较球速、进球率和落地稳定性。球踢得更快，进球并站稳的次数也会增加吗？
- **改善策略衔接。** 把带球结束时实际出现的球速、球位和机器人姿态用作射门训练的起点，检验机器人能否减少调整步数，更自然地完成射门。

### 从仿真走向真机

**目前项目仅在仿真中验证，尚未在实体 G1 上测试。** 在仿真中，系统可以直接读取球的位置和速度。换到真实球场后，需要通过相机等传感器估计球的运动，并处理遮挡、测量误差和延迟。电机响应、鞋底与地面的摩擦、足球的滚动和反弹也可能与仿真不同。

真机迁移前，还需要校准动力学参数，核对关节指令和硬件安全限制，并在仿真中测试感知误差与控制延迟的影响。后续实机验证应在有安全防护的条件下，从低速行走和轻触球开始。

> 从仿真迁移到真机（Sim2Real）仍有大量工作要做。目前，G1 Soccer 仅是一套仿真演示（Demo）。**请勿将当前仿真权重直接用于真机射门或后空翻。**
