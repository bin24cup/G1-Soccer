# Third-party components and release status

This is a local release candidate. Before publishing, choose a license for the original code and review permissions for each asset separately. A checksum verifies file identity and conveys no rights.

| Component | Source | Use |
| --- | --- | --- |
| MuJoCo, MuJoCo Warp | [MuJoCo](https://github.com/google-deepmind/mujoco), [Warp backend](https://github.com/google-deepmind/mujoco_warp) | Physics and rendering |
| MJLab | [Pinned source](https://github.com/mujocolab/mjlab/tree/8bb2bc9e187797689ec82c78c35019afd2fd0376) | G1 model, meshes, environments and RSL-RL integration |
| SuperMimic reproduction | [Pinned source](https://github.com/CuboiLeo/SuperMimic-Reproduced/tree/d9be385b3eeb13a638fb33fb200d3bfd9be9839f) | Reference tracking, motion conversion and kinematics |
| DribbleAMP | [Upstream project](https://github.com/ErykHalicki/DribbleAMP) | Locomotion references and dribble model lineage |
| Expert–Novice Soccer Dataset | [Upstream data](https://github.com/LMD-datasets/Expert-NoviceSoccerDataset) | Retargeted dribble and shot features |

External code dependencies install separately. The G1 robot model remains in the MJLab package. No simulator, upstream Git tree or complete dataset is bundled in the source archive.

The local play pack includes derived actors, normalization and decoder parameters, and the course clip `backflip__01__flip_360_001__A415`. The local training pack includes the direction initializer, two original G1 motion files and processed human motion data. Redistribution of these files has not been cleared. Verify the original motion collection, model provenance, dataset terms and any attribution requirements before publishing either ZIP. Review the simulation preview separately.
