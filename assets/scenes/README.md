# Pitch

The scene is assembled at runtime. [Course](../../configs/playback/compact_10_course.json) and [shot](../../configs/playback/compact_10_shot.json) define the ten pole coordinates, pitch limits and goal. [Start states](../../configs/envs/starts.json) override individual evaluation cases. [Field](../../src/g1_soccer/envs/field.py) constructs collision geometry, [arena](../../src/g1_soccer/visualization/arena.py) adds presentation geometry. The G1 model and meshes come from the pinned MJLab revision.
