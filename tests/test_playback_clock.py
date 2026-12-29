import pytest

from g1_soccer.visualization.playback_clock import PlaybackClock


def test_rendering_does_not_move_control_deadlines():
    c = PlaybackClock(0.02, 100.0)
    c.frame = 100.01
    assert not c.should_draw(100.025, 1, False)
    assert c.should_draw(100.039, 2, False)
    assert c.deadline(50) == 101.0
    assert c.measure(101.0, 50)
    assert c.rate == pytest.approx(1.0)


def test_resume_excludes_pause_and_reports_actual_slowdown():
    c = PlaybackClock(0.02, 0.0)
    c.restart(120.0, 200)
    assert c.deadline(200) == 120.0
    assert c.deadline(201) == pytest.approx(120.02)
    assert c.measure(121.0, 240)
    assert c.rate == pytest.approx(0.8)
    assert c.deadline(240) == pytest.approx(120.8)
