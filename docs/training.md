# Training scope

The release includes two core PPO + AMP training paths. The selected interactive checkpoints also reflect earlier work, including posture tuning and a separate sprint branch. Running the two commands below does not reproduce all historical fine-tuning runs. The policy pack holds inference weights, not optimizer snapshots. Walking and SuperMimic celebration are inference-only in this package.

## CPU preflight

First prepare the local inputs listed in [datasets](datasets.md). The weight download does not install training examples.

```bash
python scripts/download_assets.py
python scripts/train.py --task shoot --check
```

The preflight verifies task files, constructs the actor and runs a discriminator forward pass without optimization. For dribbling, separately authorized [additional assets](datasets.md) must be installed before using `python scripts/train.py --task dribble --check`. The same prerequisite applies to the dribble training command below.

## Train on a compatible CUDA device

Pick one command and run it from the repository root. The default batches are large. Check available memory before starting. Each invocation creates a new directory under `runs/training/<task>/<timestamp>/`. Supply an unused `--output` directory if needed.

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 python scripts/train.py --task dribble
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 python scripts/train.py --task shoot
```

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
