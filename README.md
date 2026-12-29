# G1 Soccer

[中文说明](README_CN.md) · [Installation](docs/installation.md) · [Control](docs/architecture.md) · [Training](docs/training.md) · [Data](docs/datasets.md)

Drive a simulated Unitree G1 through ten poles, shoot and celebrate. Four skills share a single MuJoCo scene. The robot and ball retain their physical state as control passes from one policy to the next.

![Walking, dribbling, shooting and celebrating in a single simulated attack](docs/media/play.webp)

*Edited highlights from one simulated attack. All runtime policies use simulation state. Hardware deployment has not been evaluated.*

## Play

Use a Linux x86-64 machine with Git, [uv](https://docs.astral.sh/uv/), Python 3.12 and a graphical desktop. The source archive and policy assets are separate. Obtain **g1-play-v1.zip** from the maintainer and keep it beside the extracted project folder. This local candidate has no hosted asset URL yet.

```bash
bash scripts/setup.sh
source .venv/bin/activate
python scripts/download_assets.py --directory ..
python scripts/play.py --task soccer
```

Press **Space** to start. Drag the mouse to turn the camera. Use **WASD** relative to the view. For interactive speed on a compatible NVIDIA GPU, add `--device cuda:0`. CPU playback can run below real time.

| Key | Action |
| --- | --- |
| Space | Start or pause |
| WASD / mouse drag | Move or direct the ball relative to the camera / rotate the view |
| Q | Walk to the ball and start dribbling |
| Shift + WASD | Accelerate while dribbling |
| E | Request a shot with automatic positioning and recovery. The gold lines mark the recommended range. You can also shoot from outside it. |
| R | Request a backflip when the landing area permits |
| Tab / F | Toggle mouse capture / recenter camera |
| Backspace / Esc | Reset scene / exit |

## Reproduce a run

```bash
python -m pytest -q
python scripts/evaluate.py --task soccer
python scripts/record.py --task dribble --steps 250
```

Choose `walk`, `dribble`, `shoot`, `motion` or `soccer` for playback, evaluation and recording. Evaluation uses scripted inputs with live feedback and a fixed start. Check `shot_result` and `last_result` in `runs/evaluation/soccer.json`. A finite simulation alone does not imply a goal. Videos are written to `runs/videos/`.

| Skill | Learning method | Selected checkpoint |
| --- | --- | --- |
| Walk | PPO velocity tracking | 1,300 |
| Dribble | PPO + AMP, posture tuning and a separate Shift branch | 750 / 3,750 |
| Shoot | PPO + least-squares AMP | 500 |
| Celebrate | SuperMimic reference tracking | 36,600 |

The optional training pack supports the two core PPO + AMP training entry points. The walking and celebration policies are provided for inference. See [scope and parameters](docs/training.md) and [third-party notices](THIRD_PARTY_NOTICES.md) before redistribution.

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
