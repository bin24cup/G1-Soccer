# G1 Soccer 四策略足球机器人

[English](README.md) · [安装](docs/installation.md) · [控制与衔接](docs/architecture.md) · [训练](docs/training.md) · [数据来源](docs/datasets.md)

在同一片 MuJoCo 球场中，控制宇树 G1 接近足球、带球绕过十根障碍桩、射门并后空翻庆祝。切换策略时保留机器人和足球的物理状态。

![一次仿真进攻的四个片段](docs/media/play.webp)

视频展示研究版四策略的一次连续仿真，使用仿真真值，尚未完成真机验证。后空翻参考动作来自 Bones Studio。

Training data includes [Motion Data by Bones Studio](https://bones.studio/). Use of the underlying dataset is subject to the [BONES Motion Capture Dataset License Agreement](https://huggingface.co/datasets/bones-studio/seed/blob/main/LICENSE.md).

## 启动

**[v1.0.0](https://github.com/bin24cup/G1-Soccer/releases/tag/v1.0.0) 可直接试玩行走和射门，无需重新训练。** 带球、Shift 加速和后空翻需要另行授权的文件。详见[发布清单与许可](docs/assets.md)。

使用 Linux x86-64、Python 3.12、Git、[GitHub CLI](https://cli.github.com/) 和 [uv](https://docs.astral.sh/uv/)。交互界面需要图形桌面。私有仓库只对有读取权限的账号开放。已登录 GitHub CLI 可以跳过第一行，已有对应版本源码可从项目根目录执行第四行起的命令。

```bash
gh auth login
gh repo clone bin24cup/G1-Soccer -- --branch v1.0.0 --depth 1
cd G1-Soccer
bash scripts/setup.sh
source .venv/bin/activate
python scripts/download_assets.py
python scripts/play.py --task shoot
```

按空格开始，按 **E** 让 G1 自动调整站位、射门并恢复。想自由行走可换成 `python scripts/play.py --task walk`。兼容的 NVIDIA GPU 可加 `--device cuda:0`。默认使用 CPU，首次运行需要编译 Warp 内核，运行速度可能低于实时。

| 操作 | 功能 |
| --- | --- |
| 空格 | 开始或暂停 |
| WASD、鼠标拖动 | 相对镜头移动、转动镜头 |
| E | 自动射门。金线是推荐区域，超出仍可发起射门 |
| Tab、F | 切换鼠标捕获、镜头回正 |
| Backspace、Esc | 重置场景、退出 |

完整研究版另有 **Q** 自动靠球并带球、**Shift + WASD** 加速带球和 **R** 后空翻。仅安装本次发布包时，这些按键关闭。保留原有完整资源的用户仍可用 `--task soccer`。

## 自测与训练数据

```bash
python scripts/evaluate.py --task walk
python scripts/evaluate.py --task shoot
python scripts/download_assets.py --training
python scripts/train.py --task shoot --check
python -m pytest -q
```

前两条命令无需图形桌面。固定开局的结果保存在 `runs/evaluation/`，查看 `shoot.json` 中的 `shot_result` 判断是否进球。录制视频需有 OpenGL 环境，运行 `python scripts/record.py --task shoot`。

`--training` 另外下载经 G1 重定向的 eNSD 数据，包含 1,086 个带球窗口和 197 对射门状态。`--check` 在 CPU 上检查射门网络和 AMP 数据，不更新模型。带球训练还缺方向初始化权重及走跑参考动作。行走用 PPO，带球、射门用 PPO + AMP，后空翻用 SuperMimic。详见[训练方法](docs/training.md)与[离线安装](docs/installation.md)。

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
