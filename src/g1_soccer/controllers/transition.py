import numpy as np


class Transition:
    def __init__(self, dt=0.02):
        self.dt = dt
        self.previous = None
        self.velocity = np.zeros(29)
        self.pending = False
        self.active = False

    def begin(self, last, duration=0.6):
        self.entry = np.asarray(last, float).copy()
        self.entry_velocity = np.clip(self.velocity, -1.0, 1.0)
        self.duration = duration
        self.pending = True
        self.active = True
        self.time = 0.0

    def apply(self, desired):
        desired = np.asarray(desired, float)
        if self.previous is None:
            self.previous = desired.copy()
        gap = 0.0
        limited = False
        alpha = 1.0
        correction_rate = 0.0
        if self.pending:
            self.error = self.entry - desired
            self.pending = False
            gap = float(np.abs(self.error).max())
        if self.active:
            self.time += self.dt
            s = min(self.time / self.duration, 1.0)
            h0 = 1 - 10 * s**3 + 15 * s**4 - 6 * s**5
            h1 = s - 6 * s**3 + 8 * s**4 - 3 * s**5
            # Bound the lifetime of the continuity correction, not the incoming
            # gait itself. A moving target need not be "caught" by a filter.
            result = (
                desired + h0 * self.error + self.duration * h1 * self.entry_velocity
            )
            dh0 = (-30 * s**2 + 60 * s**3 - 30 * s**4) / self.duration
            dh1 = 1 - 18 * s**2 + 32 * s**3 - 15 * s**4
            correction_rate = float(
                np.max(np.abs(dh0 * self.error + dh1 * self.entry_velocity))
            )
            alpha = 1 - h0
            if self.time + 1e-9 >= self.duration:
                result = desired.copy()
                self.active = False
        else:
            result = desired
        self.velocity = (result - self.previous) / self.dt
        self.previous = result.copy()
        return result.astype(np.float32), {
            "transition_active": self.active,
            "transition_alpha": alpha,
            "entry_target_gap_rad": gap,
            "target_rate_rad_s": float(np.abs(self.velocity).max()),
            "continuity_correction_rate_rad_s": correction_rate,
            "target_rate_limited": limited,
        }
