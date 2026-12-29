"""Exercise task selection without installing any private assets."""

import pytest

from g1_soccer.utils import assets


def test_release_task_selection(monkeypatch):
    installed = {"walk": {}, "interactive_shot": {}}
    monkeypatch.setattr(assets, "load_bundle", lambda root: {"assets": installed})
    assert assets.select_task(".", None) == "shoot"
    assert assets.select_task(".", "walk") == "walk"
    for task in ["dribble", "motion", "soccer"]:
        with pytest.raises(SystemExit, match="separately authorized"):
            assets.select_task(".", task)
    installed.update(dict.fromkeys(assets.DRIBBLE | assets.MOTION | {"sprint_actor"}))
    assert assets.select_task(".", None) == "soccer"
