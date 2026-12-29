# Four skills in one simulation

The scene advances by ten 2 ms physics steps per 20 ms control tick. MJLab supplies the G1 articulation. MuJoCo Warp integrates the scene. The viewer copies the resulting state into a MuJoCo render model. A visual net reacts to the ball and does not decide whether a goal was scored.

| Phase | Where to look | What changes |
| --- | --- | --- |
| Walk → approach | [Course](../src/g1_soccer/controllers/course.py) | Q gives the walking controller a ball-relative target. Camera orientation stays under the operator’s control. |
| Approach → dribble | [Handoff](../src/g1_soccer/controllers/handoff.py), [precision control](../src/g1_soccer/controllers/precision_drive.py) | Physical joint targets and previous actions are carried across the handoff. Entry smoothing limits upper-body transients. |
| Dribble → sprint | [Shift branch](../src/g1_soccer/controllers/sprint.py) | A separate 253-input actor receives the original normalized 252 features and a sprint fraction. At zero fraction the ordinary actor supplies the action. Playback caps the blend at 0.85 and reduces it during turns. |
| Shoot → recover | [Shooting environment](../src/g1_soccer/training/shoot/environment.py) | E checks the lane and goal line. The controller handles braking, alignment, strike, follow-through and recovery. The marked 3–5 m zone is guidance. |
| Celebrate → walk | [Motion runtime](../src/g1_soccer/policies/motion/runtime.py) | R requests preparation, reference tracking and a walking-policy landing phase. |

[Runtime manifest](../weights/manifest.yaml) binds the actors to their observation scaling, action transforms, layouts and motion clip. Walking and shooting rebuild the 29 action offsets and scales from the pinned G1 joint ranges. The dribble actor includes observation and action normalization. Its source digest identifies the checkpoint used to train the paired sprint actor. No upstream base model is needed at playback. The motion decoder and joint convention must match the velocity contract. Keeping only the four primary actor files would lose these dependencies.

[Evaluation](../src/g1_soccer/evaluation/rollout.py) follows waypoints using ball position and the same command interfaces. It never writes a target pose during the run. The interactive course randomizes kickoff, while the scripted course fixes it. Ball and goal positions, obstacle geometry and contact feedback come from simulation. A fixed-case pass is not a randomized success rate.
