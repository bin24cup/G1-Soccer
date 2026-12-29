# External motion data

The v1 downloader fetches weights only. Training samples and reference clips stay on the user's machine. Git ignores `data/raw/` and `data/processed/`.

## Optional backflip for playback

Eligible users obtain the original G1 file `g1/csv/230531/flip_360_001__A415.csv` directly from [BONES-SEED](https://huggingface.co/datasets/bones-studio/seed) under the [official terms](https://bones.studio/info/seed-license). Extract the G1 archive locally. In an activated environment run

```bash
python scripts/prepare_backflip.py --input /path/to/flip_360_001__A415.csv
python scripts/evaluate.py --task motion
```

The script checks the input digest, converts 836 source frames at 120 Hz to 348 at 50 Hz via the pinned SuperMimic converter, removes the local path from metadata, and verifies the output before installing `data/processed/motion/backflip.npz`. Existing verified references are reused. A different file is never overwritten. Without this file the course ends after shot recovery and the R key is disabled.

Training data includes [Motion Data by Bones Studio](https://bones.studio/). Use of the underlying dataset is subject to the [BONES Motion Capture Dataset License Agreement](https://bones.studio/info/seed-license).

## Training only

| Source | Historical use |
| --- | --- |
| [DribbleAMP](https://github.com/ErykHalicki/DribbleAMP) | G1 stage 2 initialization, plus walk and run motion priors. The project's intermediate direction checkpoint is also required for the interactive training stage. |
| [Expert–Novice Soccer Dataset](https://github.com/LMD-datasets/Expert-NoviceSoccerDataset/tree/f30d9f86fe822968d636662d9843f2d2cef9a62e) | 1,086 ten-frame dribble windows at 210 features per frame and 197 consecutive shot pairs from four clips. See the [MIT notice](../licenses/eNSD-LICENSE.txt). |
| BONES-SEED | The reference library used by the celebration policy contained 96 clips. Playback requires only the selected backflip. |

The historical eNSD conversion assumed 120 Hz input, which remains unconfirmed, and generated 50 Hz features. These features do not contain measured ball trajectories. The ball moves through simulated contact. The dribble sampler combines selected windows from players 5 and 6 with walk/run references.

## Rebuild the AMP inputs locally

Obtain the original files under their respective terms. From the G1 Soccer root, place the upstream checkout outside this repository. The two conversion commands are independent.

```bash
git clone https://github.com/LMD-datasets/Expert-NoviceSoccerDataset.git ../Expert-NoviceSoccerDataset
git -C ../Expert-NoviceSoccerDataset checkout f30d9f86fe822968d636662d9843f2d2cef9a62e
python scripts/prepare_ensd.py --task shoot --input ../Expert-NoviceSoccerDataset --workers 4
python scripts/prepare_ensd.py --task dribble --input ../Expert-NoviceSoccerDataset --workers 4
```

The [source list](../configs/training/ensd_sources.json) pins clip hashes and shot peaks. The converter reads `MotionData/Player*/S*.txt`, calibrates each subject, solves for G1 joint motion, smooths and resamples the result, then checks the exact NPZ digest against the [training inventory](../configs/train_assets.json). It writes only training features and a compact local manifest. Move any existing output directory aside before rebuilding. The archive name in the inventory records historical provenance. It is not a release attachment.

| Task | Files under the repository root |
| --- | --- |
| Shot | The converter writes `data/processed/shoot/ensd_direct_shot_amp50_v1/amp_pairs.npz` and its manifest. Run `python scripts/train.py --task shoot --check`. |
| Dribble | The converter writes `data/processed/dribble/expert_novice_amp50_v1/train_windows.npz` and its manifest. The additional inputs below are required before the CPU check. |

For dribble training, supply the exact authorized walk and run references at `data/raw/dribbleamp/g1_walk.pkl` and `data/raw/dribbleamp/g1_run.pkl`. The 246-input initializer `data/processed/dribble/direction_init.pt` is an intermediate project checkpoint. Neither the upstream model nor the 252-input playback export can replace it. These three inputs are excluded from v1, so the public data alone cannot reproduce this stage. See [training settings](training.md).
