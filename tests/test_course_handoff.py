import numpy as np

from g1_soccer.controllers.handoff import CourseHandoff


def test_handoff_fades_the_current_incoming_target_each_tick():
    bridge = CourseHandoff(0.02)
    outgoing = np.zeros(29, dtype=np.float32)
    bridge.apply(outgoing)
    bridge.begin(outgoing, 0.10, blend=True)

    first, _ = bridge.apply(np.ones(29))
    second, _ = bridge.apply(-np.ones(29))
    np.testing.assert_array_equal(first, outgoing)
    assert np.all((-0.1 < second) & (second < 0.0))

    for _ in range(3):
        bridge.apply(np.ones(29))
    incoming = np.full(29, 0.7, dtype=np.float32)
    final, _ = bridge.apply(incoming)
    np.testing.assert_array_equal(final, incoming)
    assert not bridge.active


def test_retiming_starts_at_the_last_sent_target():
    bridge = CourseHandoff(0.02)
    bridge.apply(np.zeros(29))
    sent, _ = bridge.apply(np.full(29, 0.03))
    bridge.begin(sent, 0.42, blend=True)
    bridge.apply(np.full(29, 0.7))
    sent, _ = bridge.apply(np.full(29, 0.7))
    bridge.begin(sent, 0.22, blend=True)
    after_retime, _ = bridge.apply(np.full(29, -0.5))
    np.testing.assert_array_equal(after_retime, sent)
