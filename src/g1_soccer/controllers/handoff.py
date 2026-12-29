"""Continuous handoff of physical joint targets in the interactive course."""

import numpy as np

from g1_soccer.controllers.transition import Transition


class CourseHandoff(Transition):
    """Crossfade each fresh target from the outgoing command's decaying motion."""

    def __init__(self, dt):
        super().__init__(dt)
        self.blending = False

    def begin(self, last, duration, *, blend=False):
        super().begin(last, duration)
        self.blending = blend

    def apply(self, desired):
        if not self.blending:
            return super().apply(desired)

        desired = np.asarray(desired, dtype=float)
        fraction = min(self.time / self.duration, 1.0)
        weight = fraction**3 * (10.0 + fraction * (-15.0 + 6.0 * fraction))
        # Integrate the outgoing target velocity with a short exponential decay.
        decay_time = 0.06
        outgoing = self.entry - self.entry_velocity * decay_time * np.expm1(
            -self.time / decay_time
        )
        result = (1.0 - weight) * outgoing + weight * desired
        self.velocity = (result - self.previous) / self.dt
        self.previous = result.copy()
        self.time += self.dt
        self.active = fraction < 1.0
        self.blending = self.active
        self.pending = False
        return result.astype(np.float32), None
