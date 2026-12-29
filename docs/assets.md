# Assets for v1.0.0

[Private release](https://github.com/bin24cup/G1-Soccer/releases/tag/v1.0.0) · [Manifest and SHA-256](../configs/release.json) · [Installation](installation.md)

## Included

| Pack | Contents | Provenance and scope |
| --- | --- | --- |
| `g1-play-v1.0.0.zip` | `walk.pt` at 1,300 and `shoot.pt` at 500 | Project PPO walking and PPO + AMP shooting checkpoints. The shooting prior uses eNSD. These files are provided for project use in this private repository. No open-source license has been selected for the original weights. |
| `g1-ensd-v1.0.0.zip` | Two screening manifests, 1,086 dribble windows, 197 shot pairs | G1 features derived from the [Expert–Novice Soccer Dataset](https://github.com/LMD-datasets/Expert-NoviceSoccerDataset/tree/f30d9f86fe822968d636662d9843f2d2cef9a62e). The upstream [MIT license](https://github.com/LMD-datasets/Expert-NoviceSoccerDataset/blob/f30d9f86fe822968d636662d9843f2d2cef9a62e/LICENSE) and copyright notice are included in both archives. |

The [eNSD notice](../licenses/eNSD-LICENSE.txt) covers upstream material. It does not license the whole repository. The processed data uses a 50 Hz target rate. The assumed 120 Hz source rate is unconfirmed. See [data notes](datasets.md).

## Local research assets excluded from the release

| Files | Reason and next step |
| --- | --- |
| `base.pt`, `direction_init.pt`, `dribble.pt`, `sprint.pt` | The dribble lineage starts at [DribbleAMP](https://github.com/ErykHalicki/DribbleAMP) G1 stage 2. No explicit redistribution grant was located for the checkpoint or its fine-tuned variants. Obtain written permission covering the original and adapted weights before sharing. |
| `g1_walk.pkl`, `g1_run.pkl` | The motion files need separate provenance and distribution terms. Request them from the upstream maintainers. A license for the training software alone does not establish rights to these clips. |
| `backflip.npz`, `motion.pt`, `velocity_contract.pt` | The reference was resampled from BONES-SEED file `g1/csv/230531/flip_360_001__A415.csv`. The [BONES terms](https://huggingface.co/datasets/bones-studio/seed/blob/main/LICENSE.md) distinguish data from trained results. Confirm eligibility, permitted use, attribution and non-extractability for results. Obtain separate permission for sharing the clip with third parties. |

Training data includes [Motion Data by Bones Studio](https://bones.studio/). Use of the underlying dataset is subject to the [BONES Motion Capture Dataset License Agreement](https://huggingface.co/datasets/bones-studio/seed/blob/main/LICENSE.md). This reference is used for the research backflip only.

The [full playback manifest](../configs/play_assets.json) and [full training manifest](../configs/train_assets.json) document the original local installation. Users who already have authorized copies of `g1-play-v1.zip` and `g1-train-v1.zip` can supply them via `--directory` from a separate local folder. The GitHub downloader never requests these archives. Do not substitute unrelated models or untrusted pickle files.
