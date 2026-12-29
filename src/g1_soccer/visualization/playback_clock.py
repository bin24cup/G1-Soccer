"""Wall-time deadlines independent of rendering and keyboard polling."""


class PlaybackClock:
    def __init__(self, dt, now):
        self.dt = dt
        self.restart(now, 0)

    def restart(self, now, steps):
        self.origin = self.sample = now
        self.first = self.last = steps
        self.rate = None
        self.frame = now
        self.rendered = 0
        self.fps = None

    def deadline(self, steps):
        return self.origin + (steps - self.first) * self.dt

    def measure(self, now, steps):
        elapsed = now - self.sample
        if elapsed < 1.0:
            return False
        self.rate = (steps - self.last) * self.dt / elapsed
        self.fps = self.rendered / elapsed
        self.sample, self.last, self.rendered = now, steps, 0
        return True

    def should_draw(self, now, steps, paused):
        if paused:
            return now >= self.frame + 1.0 / 30.0
        # Prefer one new image per 50 Hz tick. When behind, prioritize actual
        # physics and still draw periodically so the window stays responsive.
        return now < self.deadline(steps) or now - self.frame >= 0.065
