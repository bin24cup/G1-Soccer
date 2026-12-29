"""Run the pinned SuperMimic trainer on user-supplied G1 tracks."""

import json
from dataclasses import asdict
from pathlib import Path

import torch


def settings(root, output, library, foundation):
    from supermimic.config import TrainConfig
    from supermimic.envs.mdp.motion_library import discover_npz

    opts = json.loads((root / "configs/training/motion.json").read_text())
    stage = "hard-skills" if foundation else "foundation"
    cfg = TrainConfig(run_name=output.name, log_root=output.parent, seed=opts["seed"])
    cfg.env.num_envs = opts[stage]["num_envs"]
    cfg.env.future_frames = opts["future_frames"]
    cfg.env.anchor_obs = opts["anchor_obs"]
    cfg.env.compact_library = True
    cfg.policy.goal_dim = cfg.env.future_frames * 68 + (9 if cfg.env.anchor_obs else 0)
    cfg.policy_trainer.anchor_obs = cfg.env.anchor_obs
    cfg.schedule.total_iterations = opts["total_iterations"]
    cfg.schedule.max_hours = opts[stage]["max_hours"]
    path = (library or root / "data/processed/motion").resolve()
    if path.is_dir():
        cfg.data.npz_dir = path
        files = discover_npz(path)
    elif path.is_file() and path.suffix == ".pt":
        cfg.data.library = path
        files = [path]
    else:
        files = []
    if not files:
        raise SystemExit(
            "Supply --library with G1 NPZ directory or compact .pt. See docs/datasets.md."
        )
    if foundation:
        if not foundation.is_file():
            raise SystemExit("Missing full foundation training checkpoint")
        cfg.resume = foundation.resolve()
    return cfg, files


def check_checkpoint(path, policy, bins):
    # Validate before calling the upstream trainer, which expects a full trusted checkpoint.
    with torch.serialization.safe_globals([type(Path())]):
        ck = torch.load(path, map_location="cpu", weights_only=True)
    keys = {
        "wm",
        "policy",
        "critic",
        "policy_opt",
        "critic_opt",
        "wm_opt",
        "iteration",
        "num_updates",
        "bin_return",
        "bin_memory",
    }
    if keys - ck.keys():
        raise SystemExit(
            "Use a full foundation checkpoint. The playback actor cannot resume training."
        )
    if ck["bin_return"].shape != bins.shape or ck["bin_memory"].shape != bins.shape:
        raise SystemExit(
            "Use the same motion library and clip ordering as the foundation run."
        )
    policy.load_state_dict(ck["policy"], strict=True)
    return ck["iteration"]


def preflight(cfg, files):
    from supermimic.envs import SuperMimicEnvCfgArgs, make_env
    from supermimic.policy.nets import Policy

    opts = asdict(cfg.env)
    opts.update(num_envs=1, replay_capacity=64)
    args = SuperMimicEnvCfgArgs(npz_files=list(map(str, files)), seed=cfg.seed, **opts)
    env = make_env(args, device="cpu")
    try:
        motion = env.command_manager.get_term("motion")
        policy = Policy(cfg.policy).eval()
        if cfg.resume:
            start = check_checkpoint(cfg.resume, policy, motion.bin_return)
            if start >= cfg.schedule.total_iterations:
                raise SystemExit(
                    "The supplied checkpoint already reached the configured limit."
                )
        with torch.inference_mode():
            obs, _ = env.reset()
            action = policy(obs["policy"], obs["goal"])
            if action.shape != (1, 29) or not torch.isfinite(action).all():
                raise ValueError("Invalid G1 motion action")
            print(
                "SuperMimic:",
                motion.library.num_clips,
                "clips,",
                list(obs["policy"].shape),
                list(obs["goal"].shape),
                "->",
                list(action.shape),
                "without updates",
            )
    finally:
        env.close()


def run(root, output, *, check, library, foundation):
    cfg, files = settings(root, output, library, foundation)
    if check:
        preflight(cfg, files)
        return
    from supermimic.training.loop import Trainer

    if foundation:
        # An inference export lacks the world model, optimizers and sampler state.
        from supermimic.envs.mdp.motion_library import MotionLibrary
        from supermimic.envs.tracking_env_cfg import TRACKED_BODIES
        from supermimic.policy.nets import Policy

        lib = MotionLibrary(
            files, TRACKED_BODIES, torch.zeros(29), device="cpu", compact=True
        )
        start = check_checkpoint(
            cfg.resume, Policy(cfg.policy), torch.empty(lib.num_bins)
        )
        if start >= cfg.schedule.total_iterations:
            raise SystemExit(
                "The supplied checkpoint already reached the configured limit."
            )
    output.mkdir(parents=True, exist_ok=False)
    Trainer(cfg).run()
