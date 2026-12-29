# Motion data

| Source | Research input | Use |
| --- | --- | --- |
| [Expert–Novice Soccer Dataset](https://github.com/LMD-datasets/Expert-NoviceSoccerDataset) | 1,086 dribble windows | Motion style, 10 frames × 210 features, 50 Hz |
| [DribbleAMP](https://github.com/ErykHalicki/DribbleAMP) | G1 walk and run clips | General locomotion prior |
| Expert–Novice Soccer Dataset | 197 consecutive pairs from four shot clips | Shot style, two frames of 29 joint positions and 29 velocities |
| [BONES-SEED](https://huggingface.co/datasets/bones-studio/seed) | One 348-frame backflip at 50 Hz | Reference for SuperMimic playback |

The human data revision is `f30d9f86fe822968d636662d9843f2d2cef9a62e`. The retargeting pipeline assumed 120 Hz for the source clips. This source rate remains unconfirmed. The processed reference windows do not include recorded ball trajectories or certify dynamically feasible performance. Ball motion comes from contact in the simulator.

The dribble sampler draws half of each batch from retargeted players 5 and 6, weighting windows inversely by clip length. The rest comes equally from walking and running. The original screening manifests describe additional source splits. The release contains only the eNSD features and screening manifests listed under train in [release.json](../configs/release.json). Walk/run and backflip clips are excluded. It does not contain the full human dataset, a raw retargeting pipeline or the complete celebration training library.

See [third-party notices](../THIRD_PARTY_NOTICES.md) for the distribution status.
