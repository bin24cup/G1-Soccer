# G1 Soccer

[中文说明](README_CN.md) · [Installation](docs/installation.md) · [Control](docs/architecture.md) · [Training](docs/training.md) · [Data](docs/datasets.md)

Drive a simulated Unitree G1 through ten poles, shoot and celebrate. Four skills share a single MuJoCo scene. The robot and ball retain their physical state as control passes from one policy to the next.

![Walking, dribbling, shooting and celebrating in a single simulated attack](docs/media/play.webp)

Edited highlights from one simulated attack with all four research policies. The controller uses simulator state. Hardware deployment has not been tested. The backflip uses a Bones Studio reference.

Training data includes [Motion Data by Bones Studio](https://bones.studio/). Use of the underlying dataset is subject to the [BONES Motion Capture Dataset License Agreement](https://huggingface.co/datasets/bones-studio/seed/blob/main/LICENSE.md).

## Play

**[v1.0.0](https://github.com/bin24cup/G1-Soccer/releases/tag/v1.0.0) includes playable walking and shooting policies.** Dribbling, sprinting and celebrating require separately authorized files. See [asset list and permissions](docs/assets.md).

Use Linux x86-64, Python 3.12, Git, [GitHub CLI](https://cli.github.com/) and [uv](https://docs.astral.sh/uv/). Interactive playback requires a graphical desktop. Your account needs read access to this private repository. Skip login if already authenticated. If you have the tagged source, start with the setup script in the project root.

```bash
gh auth login
gh repo clone bin24cup/G1-Soccer -- --branch v1.0.0 --depth 1
cd G1-Soccer
bash scripts/setup.sh
source .venv/bin/activate
python scripts/download_assets.py
python scripts/play.py --task shoot
```

Press **Space** to start and **E** to let G1 position itself, shoot and recover. For free walking run `python scripts/play.py --task walk`. Add `--device cuda:0` for a compatible NVIDIA GPU. CPU is the default and can run below real time. Warp compiles kernels on first use.

| Key | Action |
| --- | --- |
| Space | Start or pause |
| WASD / mouse drag | Move relative to the camera / rotate the view |
| E | Request a shot. The gold lines mark the recommended range. Shooting is also available outside it. |
| Tab / F | Toggle mouse capture / recenter camera |
| Backspace / Esc | Reset scene / exit |

The full research setup adds **Q** to approach and dribble, **Shift + WASD** to sprint with the ball and **R** to request a backflip. These controls are disabled with the release packs alone. Existing installations with the complete local assets can use `--task soccer`.

## Evaluation and training data

```bash
python scripts/evaluate.py --task walk
python scripts/evaluate.py --task shoot
python scripts/download_assets.py --training
python scripts/train.py --task shoot --check
python -m pytest -q
```

The first two commands run without a display. Check `shot_result` in `runs/evaluation/shoot.json` for the fixed-start shot. With an OpenGL context, run `python scripts/record.py --task shoot` to record a video.

`--training` adds 1,086 dribble windows and 197 shot pairs retargeted from eNSD. The CPU preflight with `--check` builds a shot AMP batch without updating weights. Dribble training also requires a direction initializer and walk/run references. See [training](docs/training.md) and [offline installation](docs/installation.md).

| Skill | Method | Research checkpoint | In v1.0.0 |
| --- | --- | ---: | --- |
| Walk | PPO velocity tracking | 1,300 | Yes |
| Dribble | PPO + AMP, posture tuning and a separate Shift branch | 750 / 3,750 | No |
| Shoot | PPO + least-squares AMP | 500 | Yes |
| Celebrate | SuperMimic reference tracking | 36,600 | No |

## About this course project

The author built G1 Soccer as a final project for a reinforcement learning course. The project follows a single attack from approach to celebration. The documentation explains how the author prepared motion data, trained each skill and evaluated the policies in simulation. There is room to improve every step, from selecting demonstrations to switching between policies.

If you are new to reinforcement learning for robotics, you are welcome to use this project as a starting point. Pick a part of the system that interests you and try out your own ideas. **You can start experimenting with the playable demo without retraining any policies.**

### Ideas to explore

- **Expand the motion dataset.** Add human demonstrations of sudden stops, changes of direction, alternating touches with both feet and shots on the move. Observe how the choice of reference motions affects the G1's stride length, swing timing and posture.
- **Experiment with rewards.** Vary the weights of the task and AMP style rewards. Compare ball speed, scoring rate and balance after the kick from the same starting conditions. Does kicking harder lead to more goals where the robot also stays on its feet?
- **Improve policy handoffs.** Start shooting episodes with ball positions, ball velocities and robot poses recorded at the end of dribbling episodes. Test whether the robot takes fewer adjustment steps and moves more naturally into the shot.

### From simulation to hardware

**G1 Soccer has been evaluated only in simulation. It has not been tested on a physical G1.** The simulator provides the ball's position and velocity directly. On a real pitch, the robot would need to estimate the ball's motion from cameras or other sensors while handling occlusion, measurement error and latency. Motor response, traction underfoot and the way the ball rolls and bounces may also differ from the simulation.

Before hardware trials, calibrate the dynamics, verify joint commands and hardware safety limits, and test the effects of perception errors and control delays in simulation. Initial hardware tests should begin with slow walking and gentle touches on the ball under appropriate physical safeguards.

> Transferring these skills to hardware (Sim2Real) still requires substantial work. G1 Soccer is currently a simulation demo. **Do not deploy the simulation checkpoints directly on a physical robot for shots or backflips.**
