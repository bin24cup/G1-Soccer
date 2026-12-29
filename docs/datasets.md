# External motion data

The v1.1.0 downloader fetches weights only. Training samples and reference clips stay on the user's machine. Git ignores `data/raw/` and `data/processed/`.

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

Obtain source files under their respective terms. The [training input inventory](../configs/train_assets.json) lists the exact processed files used by the historical training checks. The name of the historical archive is retained for provenance. This version includes neither an automatic training dataset downloader nor a complete raw eNSD reproduction pipeline. `scripts/prepare_data.py` checks existing features and constructs batches. See [training scope](training.md).
