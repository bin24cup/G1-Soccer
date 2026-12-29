"""Build the optional backflip reference from a locally authorized BONES-SEED CSV."""

import argparse
import json
import os
import tempfile
from pathlib import Path

from download_assets import ROOT, digest


def prepare(csv_path, root=ROOT):
    info = json.loads((root / "weights/manifest.yaml").read_text())["assets"]["celebration_clip"]
    target = root / info["path"]
    if target.resolve() != target or not target.is_relative_to(root / "data"):
        raise ValueError("Invalid local reference destination")
    if target.exists():
        if digest(target) in (info["sha256"], info["local_sha256"]):
            return target
        raise ValueError(f"Existing reference differs. Back up and move {target} first.")
    if digest(csv_path) != info["csv_sha256"]:
        raise ValueError("Expected the original G1 CSV 230531/flip_360_001__A415.csv. See docs/datasets.md.")
    import numpy as np
    from supermimic.data.motion_convert import convert_csv_to_npz

    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as work:
        raw = Path(work) / "raw.npz"
        result = convert_csv_to_npz(csv_path, raw, 120.0, 50.0)
        if (result["input_frames"], result["output_frames"]) != (836, 348):
            raise ValueError("Unexpected reference length")
        with np.load(raw, allow_pickle=False) as clip:
            fields = dict(clip)
        # Local paths must not affect the digest or leak into the reference.
        fields["source"] = np.array("flip_360_001__A415.csv")
        temp = Path(work) / "ref.npz"
        np.savez(temp, **fields)
        if digest(temp) != info["local_sha256"]:
            raise ValueError("Reference differs from the verified conversion. Check the pinned dependencies.")
        os.link(temp, target)
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Original G1 CSV file")
    try:
        print("Verified 348 frames at 50 Hz:", prepare(parser.parse_args().input))
    except (OSError, ValueError) as exc:
        raise SystemExit(str(exc))
