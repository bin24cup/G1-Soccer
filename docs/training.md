# Training four G1 skills

[train.py](../scripts/train.py) selects one of four training paths. The model pack is for playback. These commands do not require the playback ZIP. The historical posture tuning and sprint training stages are outside this release.

## CPU checks

Prepare the [local inputs](datasets.md) for the selected task. Each check runs without optimizer updates. Walking needs no input files. Walking and motion check a forward pass in one CPU environment. The AMP checks verify files, construct the actor and score an expert batch with the discriminator.

```bash
python scripts/train.py --task walk --check
python scripts/train.py --task dribble --check
python scripts/train.py --task shoot --check
python scripts/train.py --task motion --check
```

## Start a run

Select one command on a compatible CUDA device. The default batches are large. Each invocation uses a fresh directory under `runs/training/<task>/<timestamp>/`. An unused directory can be set with `--output`.

```bash
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0
python scripts/train.py --task walk
python scripts/train.py --task dribble
python scripts/train.py --task shoot
python scripts/train.py --task motion
```

## Walking

The [walking runner](../src/g1_soccer/training/walk/train.py) uses MJLab velocity PPO on the [soccer robot](../src/g1_soccer/envs/walk/task.py) with the ball parked. The actor receives 99 inputs and outputs 29 joint commands. The critic receives 111 inputs. The [preset](../configs/training/walk.json) uses 8,192 environments, 24 steps per rollout, 3,000 iterations and a save interval of 50. Playback uses the selected iteration 1,300.

## Dribbling and shooting

| Setting | [Dribble](../configs/training/dribble.json) | [Shoot](../configs/training/shoot_ppo_amp_ensd.json) |
| --- | ---: | ---: |
| Iterations | 30,000 | 20,000 |
| Environments × control steps | 8,192 × 32 | 8,192 × 32 |
| PPO epochs / minibatch | 4 / 32,768 | 4 / 32,768 |
| Initial actor learning rate | 0.00003 | 0.0001 |
| AMP updates per iteration | 4 | 4 |
| Validation / save interval | 250 / 100 | 250 / 100 |
| Actor inputs / joint outputs | 252 / 29 | 248 / 29 |

Dribbling initializes from a 246-input direction policy, appending zero-initialized input columns. The discriminator scores ten-frame windows. A weight of 0.30 scales the added style term. Turns and stops reduce the style incentive. The optional 253rd sprint input belongs to the separate Shift branch used at playback.

Shooting trains a separate discriminator on adjacent joint states. Its reward mixes 70% task and 30% style, with motion and phase gating. The task tracks support, swing, ball contact, follow-through and recovery. The first stage starts at 3–5 m, then widens to 3–10 m.

Training writes metrics, validation records and checkpoints into the run directory. Never substitute an arbitrary training checkpoint for a released actor. The observation transform, controller, joint order and referenced model versions must match. Keep the original release manifests for playback.

## Celebration

The [motion runner](../src/g1_soccer/training/motion/train.py) calls the pinned SuperMimic trainer. The policy reads 930 history values and 689 goal values, then predicts 29 joint commands. The goal combines ten future reference frames with nine anchor values. The [preset](../configs/training/motion.json) allows up to eight hours with 8,192 environments for foundation training, then up to four hours with 4,096 environments for hard skills. The total iteration ceiling is 320,000. Resuming preserves the saved counter.

The default library is `data/processed/motion/`. A single converted backflip is enough to test the interface. Recreating the 96-clip experiment requires the corresponding library. Use only trusted local NPZ directories, compact libraries and checkpoints. For the second stage use the same clips in the same order and a full foundation training checkpoint with world model, critic, optimizers and sampling state. The released motion actor cannot resume that run.

```bash
python scripts/train.py --task motion --library /path/to/g1_tracks --check
python scripts/train.py --task motion --library /path/to/g1_tracks --foundation /path/to/ckpt_latest.pt --check
```

Remove `--check` to train the selected stage on CUDA.
