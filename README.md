# G1 Soccer

[中文说明](README_CN.md) · [Installation](docs/installation.md) · [Control](docs/architecture.md) · [Training](docs/training.md) · [Data](docs/datasets.md)

Drive a simulated Unitree G1 through ten poles, shoot and celebrate. Four skills share a single MuJoCo scene. The robot and ball retain their physical state as control passes from one policy to the next.

![Walking, dribbling, shooting and celebrating in a single simulated attack](docs/media/play.webp)

Edited highlights from one simulated attack with all four research policies. The controller uses simulator state. Hardware deployment has not been tested. The backflip uses a Bones Studio reference.

Training data includes [Motion Data by Bones Studio](https://bones.studio/). Use of the underlying dataset is subject to the [BONES Motion Capture Dataset License Agreement](https://huggingface.co/datasets/bones-studio/seed/blob/main/LICENSE.md).

## Play

**[Private v1](https://github.com/bin24cup/G1-Soccer/releases/tag/v1) includes all four policies without datasets.** Walk, dribble, sprint and shoot immediately after setup. The optional backflip in the video needs one local reference clip. The other controls remain available without it.

Use Linux x86-64, Python 3.12, Git, [GitHub CLI](https://cli.github.com/), [uv](https://docs.astral.sh/uv/) and a graphical desktop. Skip login if authenticated. If you have the tagged source, start with the setup script in the project root.

```bash
gh auth login
gh repo clone bin24cup/G1-Soccer -- --branch v1 --depth 1
cd G1-Soccer
bash scripts/setup.sh
source .venv/bin/activate
python scripts/download_assets.py
python scripts/play.py --task soccer
```

Press Space to start. CPU is the default. Warp compiles kernels on first use. Add `--device cuda:0` on a compatible NVIDIA GPU.

| Key | Action |
| --- | --- |
| Space | Start or pause |
| WASD / mouse drag | Walk or direct the ball relative to the camera / rotate the view |
| Q | Approach the ball and start dribbling |
| Shift + WASD | Sprint while dribbling |
| E | Position, shoot and recover. The gold lines mark the recommended range |
| R | Celebrate with a backflip when the local reference is installed |
| Tab / F | Toggle mouse capture / recenter camera |
| Backspace / Esc | Reset scene / exit |

## Models and data provenance

| Skill | Included models | Training resources | Additional data for playback |
| --- | --- | --- | --- |
| Walk | PPO at 1,300 | Simulated velocity commands | None |
| Dribble and sprint | Dribble at 750 and sprint at 3,750 | [DribbleAMP](https://github.com/ErykHalicki/DribbleAMP) G1 stage 2 initialization, walk/run references and [eNSD](https://github.com/LMD-datasets/Expert-NoviceSoccerDataset) dribbles | None |
| Shoot | PPO + AMP at 500 | eNSD shot clips | None |
| Celebrate | SuperMimic at 36,600 with paired decoder parameters | [BONES-SEED](https://huggingface.co/datasets/bones-studio/seed) motion library | One G1 backflip CSV |

AMP training used 1,086 dribble windows and 197 shot pairs. The actors run independently of those samples. SuperMimic reads future reference frames at every control step.

### Optional backflip

Eligible users can obtain `g1/csv/230531/flip_360_001__A415.csv` directly from [BONES-SEED](https://huggingface.co/datasets/bones-studio/seed) under its [license](https://bones.studio/info/seed-license). Replace the example path with your own file. The converter produces 348 frames at 50 Hz locally. Restart playback and press R.

```bash
python scripts/prepare_backflip.py --input /path/to/flip_360_001__A415.csv
python scripts/play.py --task soccer
```

**Scope of use**　This is the author's private course archive. Attribution grants no additional redistribution rights. Public distribution of fine-tuned DribbleAMP policies remains unconfirmed. Verify eligibility and terms for the BONES-SEED results and rendered preview before making the repository public or sharing it. See [assets](docs/assets.md) and [third-party notices](THIRD_PARTY_NOTICES.md).

## Evaluation and training

```bash
python scripts/evaluate.py --task soccer
python -m pytest -q
```

For the fixed start, check `shot_result` and `last_result` in `runs/evaluation/soccer.json`. With no reference the scripted run ends after shot recovery. To record, run `python scripts/record.py --task soccer`.

## Code guide

Start with [play.py](scripts/play.py), then follow [keyboard input](src/g1_soccer/visualization/dribble.py) into the [course controller](src/g1_soccer/controllers/course.py). All four skills share one physical state and run at 50 Hz. The [control guide](docs/architecture.md) explains how the controller switches skills during an attack.

The [training CLI](scripts/train.py) covers all four tasks. Try walking first. Its CPU check needs no weights or demonstration data.

```bash
python scripts/train.py --task walk --check
```

Dribbling and shooting use PPO with AMP. [Rebuild the examples](scripts/prepare_ensd.py) from a local eNSD checkout. Dribbling also needs an intermediate project checkpoint and walk/run references. SuperMimic tracks the celebration motion. See [data preparation](docs/datasets.md) and [training settings](docs/training.md). The release includes inference weights. Full optimizer snapshots and the separate posture and Shift training runs are omitted.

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
