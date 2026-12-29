def state_numpy(env, joint_ids, torso_id):
    d = env.scene["robot"].data

    def n(x):
        return x.detach().cpu().numpy().copy()

    return {
        "joint_pos": n(d.joint_pos[0, joint_ids]),
        "joint_vel": n(d.joint_vel[0, joint_ids]),
        "pelvis_pos": n(d.root_link_pos_w[0]),
        "pelvis_quat": n(d.root_link_quat_w[0]),
        "torso_pos": n(d.body_link_pos_w[0, torso_id]),
        "torso_quat": n(d.body_link_quat_w[0, torso_id]),
        "ang_vel_b": n(d.root_link_ang_vel_b[0]),
        "ball_pos": n(env.scene["ball"].data.root_link_pos_w[0]),
    }
