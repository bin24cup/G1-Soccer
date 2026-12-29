"""Rebuild screened AMP examples from a local Expert-Novice Soccer Dataset checkout."""

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from download_assets import ROOT, digest


def source_file(path, key):
    player, clip = key.split("_s")
    return path / "MotionData" / player.capitalize() / f"S{int(clip):02d}.txt"


def build(task, source, workers):
    catalog = json.loads((ROOT / "configs/training/ensd_sources.json").read_text())
    expected = json.loads((ROOT / "configs/train_assets.json").read_text())["files"]
    output, expected_hash = next(
        (ROOT / k, v)
        for k, v in expected.items()
        if f"/{task}/" in k and k.endswith(".npz")
    )
    if output.parent.exists():
        raise SystemExit(
            f"Destination already exists. Keep or move it first: {output.parent}"
        )
    selected = catalog[task]
    players = {key.split("_")[0] for key in selected}
    inputs = {
        k: v for k, v in catalog["calibration"].items() if k.split("_")[0] in players
    }
    inputs.update(
        {k: v["sha256"] if task == "shoot" else v for k, v in selected.items()}
    )
    for key, sha in inputs.items():
        path = source_file(source, key)
        if not path.is_file() or digest(path) != sha:
            raise SystemExit(
                f"Missing or changed clip {path}. Use eNSD revision {catalog['commit']}."
            )
    from g1_soccer.data.retarget import solve

    output.parent.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent.parent) as temp:
        work = Path(temp)
        with ProcessPoolExecutor(max_workers=workers) as pool:
            jobs = []
            for key in selected:
                player, clip = key[6:].split("_s")
                jobs.append(
                    pool.submit(
                        solve,
                        int(player),
                        int(clip),
                        work,
                        14.0 if task == "shoot" else 80.0,
                        source,
                    )
                )
            for key, job in zip(selected, jobs, strict=True):
                report = job.result()
                print(
                    f"{key}   mean IK error {1000 * report['mean_ik_target_error_m']:.1f} mm",
                    flush=True,
                )
        from g1_soccer.data.ensd import export

        dest = work / "features"
        dest.mkdir()
        path, count = export(task, work, dest, selected)
        if digest(path) != expected_hash:
            raise SystemExit(
                "Features differ from the reference. Check pinned dependencies and source revision."
            )
        meta = {
            "schema": "g1-ensd-local-v1",
            "source_commit": catalog["commit"],
            "source_fps_assumed": 120,
            "target_fps": 50,
            "files": {
                "train": {"sha256": expected_hash, "count": count, "path": path.name}
            },
        }
        (dest / "manifest.json").write_text(json.dumps(meta, indent=2) + "\n")
        dest.rename(output.parent)
        print(f"Verified {count} {task} examples at {output}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--input", required=True, type=Path, help="Directory containing MotionData/"
    )
    p.add_argument("--task", choices=["dribble", "shoot"], required=True)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    if args.workers < 1:
        p.error("Use at least one worker")
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = "1"
    build(args.task, args.input.resolve(), args.workers)


if __name__ == "__main__":
    main()
