# Third-party components and release status

See the [v1.1.0 asset inventory](docs/assets.md) and [eNSD MIT notice](licenses/eNSD-LICENSE.txt). Original code and project weights have no new redistribution grant.

| Component | Source | Use |
| --- | --- | --- |
| MuJoCo, MuJoCo Warp | [MuJoCo](https://github.com/google-deepmind/mujoco), [Warp backend](https://github.com/google-deepmind/mujoco_warp) | Physics and rendering |
| MJLab | [Pinned source](https://github.com/mujocolab/mjlab/tree/8bb2bc9e187797689ec82c78c35019afd2fd0376) | G1 model, meshes, environments and RSL-RL integration |
| SuperMimic reproduction | [Pinned source](https://github.com/CuboiLeo/SuperMimic-Reproduced/tree/d9be385b3eeb13a638fb33fb200d3bfd9be9839f) | Reference tracking, motion conversion and kinematics |
| DribbleAMP | [Upstream project](https://github.com/ErykHalicki/DribbleAMP) | Locomotion references and dribble model lineage |
| Expert–Novice Soccer Dataset | [Upstream data](https://github.com/LMD-datasets/Expert-NoviceSoccerDataset) | Retargeted dribble and shot features |

External code dependencies install separately. The G1 robot model remains in the MJLab package. No simulator, upstream Git tree or complete dataset is bundled in the source archive.

Training data includes [Motion Data by Bones Studio](https://bones.studio/). Use of the underlying dataset is subject to the [BONES Motion Capture Dataset License Agreement](https://huggingface.co/datasets/bones-studio/seed/blob/main/LICENSE.md).
