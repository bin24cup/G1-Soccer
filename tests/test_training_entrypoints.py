"""Training CLI contracts that can run without checkpoints or a GPU."""

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def invoke(name, *args):
    return subprocess.run(
        [sys.executable, str(ROOT / "scripts" / name), *args],
        check=False,
        capture_output=True,
        text=True,
        cwd=ROOT,
    )


def test_four_training_tasks():
    result = invoke("train.py", "--help")
    assert result.returncode == 0
    assert "{walk,dribble,shoot,motion}" in result.stdout
    result = invoke("train.py", "--task", "walk", "--foundation", "actor.pt")
    assert result.returncode == 2
    assert "require --task motion" in result.stderr


@pytest.mark.parametrize("task", ["dribble", "shoot"])
def test_retarget_missing_source_no_training(tmp_path, task):
    dest = tmp_path / "scripts"
    dest.mkdir()
    for name in ("prepare_ensd.py", "download_assets.py"):
        (dest / name).write_bytes((ROOT / "scripts" / name).read_bytes())
    (tmp_path / "configs").symlink_to(ROOT / "configs", target_is_directory=True)
    result = invoke(dest / "prepare_ensd.py", "--task", task, "--input", str(tmp_path))
    assert result.returncode != 0
    assert "Missing or changed clip" in result.stderr
    assert not (tmp_path / "data").exists()


def test_motion_resume_rejects_inference_actor(tmp_path):
    torch = pytest.importorskip("torch")
    from g1_soccer.training.motion.train import check_checkpoint

    path = tmp_path / "actor.pt"
    torch.save({"policy": {}}, path)
    with pytest.raises(SystemExit, match="full foundation checkpoint"):
        check_checkpoint(path, None, None)
