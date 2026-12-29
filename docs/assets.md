# Private v1.1.0 model inventory

[Release](https://github.com/bin24cup/G1-Soccer/releases/tag/v1.1.0) · [Checksums](../configs/release.json) · [Installation](installation.md)

The archive contains six model or interface files and the [eNSD notice](../licenses/eNSD-LICENSE.txt). It excludes motion data, raw upstream model files and optimizer snapshots.

| File | Role |
| --- | --- |
| `walk/walk.pt` | Native PPO actor at 1,300 |
| `dribble/actor.pt` | Fine-tuned 252-input actor at 750 and its normalization statistics |
| `dribble/sprint.pt` | 253-input Shift actor at 3,750, paired with the above actor |
| `shoot/shoot.pt` | PPO + AMP agent at 500 |
| `motion/motion.pt` | SuperMimic policy at 36,600 |
| `motion/velocity_contract.pt` | Joint order, nominal pose and paired decoder interface |

The [runtime manifest](../weights/manifest.yaml) pins the inference files. The sprint actor references the SHA-256 of the original training checkpoint. The slim export has its own checksum and retains the original identity in `source_sha256`. The [original local inventory](../configs/play_assets.json) is for provenance only.

## Rights and access

This release is for the owner's private archive. No license for public redistribution of the fine-tuned [DribbleAMP](https://github.com/ErykHalicki/DribbleAMP) actors has been verified. Removing the initialization checkpoint at runtime does not change the training lineage.

The [BONES terms](https://bones.studio/info/seed-license) distinguish trained results from the source data. Confirm eligibility, applicable terms for the model and rendered preview, non-extractability of underlying data, and attribution before sharing. The private setting alone does not establish eligibility. The reference is supplied locally by an eligible user. See [dataset instructions](datasets.md).

Training data includes [Motion Data by Bones Studio](https://bones.studio/). Use of the underlying dataset is subject to the [BONES Motion Capture Dataset License Agreement](https://bones.studio/info/seed-license).
