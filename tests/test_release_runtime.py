"""Exercise task selection without installing any private assets."""

import pytest

from g1_soccer.utils import assets


def test_release_task_selection(monkeypatch):
    installed = {"walk": {}, "interactive_shot": {}}
    monkeypatch.setattr(assets, "load_bundle", lambda root: {"assets": installed})
    assert assets.select_task(".", None) == "shoot"
    assert assets.select_task(".", "walk") == "walk"
    for task in ["dribble", "motion", "soccer"]:
        with pytest.raises(SystemExit, match="download_assets"):
            assets.select_task(".", task)
    installed.update(dict.fromkeys(assets.DRIBBLE | {"sprint_actor", "motion", "velocity_contract"}))
    assert assets.select_task(".", None) == "soccer"
    assert assets.select_task(".", "dribble") == "dribble"
    with pytest.raises(SystemExit, match="prepare_backflip"):
        assets.select_task(".", "motion")
    installed["celebration_clip"] = {}
    assert assets.select_task(".", "motion") == "motion"
    assert assets.select_task(".", None) == "soccer"


def test_local_backflip_rejects_unrelated_source(tmp_path, monkeypatch):
    import shutil
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root / "scripts"))
    from prepare_backflip import prepare

    (tmp_path / "weights").mkdir()
    shutil.copy(root / "weights/manifest.yaml", tmp_path / "weights")
    wrong = tmp_path / "other.csv"
    wrong.write_text("0,1,2")
    with pytest.raises(ValueError, match="original G1 CSV"):
        prepare(wrong, root=tmp_path)
    assert not (tmp_path / "data").exists()
    existing = tmp_path / "data/processed/motion/backflip.npz"
    existing.parent.mkdir(parents=True)
    existing.write_bytes(b"custom")
    with pytest.raises(ValueError, match="Existing reference"):
        prepare(wrong, root=tmp_path)
    assert existing.read_bytes() == b"custom"
