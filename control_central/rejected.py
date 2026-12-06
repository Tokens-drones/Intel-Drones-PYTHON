import numpy as np


class RejectedZones:
    """Memoria compartida de lugares donde ya se descartó una detección."""
    def __init__(self, radius):
        self.radius = radius
        self._points = []

    def add(self, pos):
        self._points.append(np.array(pos, dtype=float))

    def contains(self, pos):
        return any(np.linalg.norm(np.asarray(pos, dtype=float) - p) <= self.radius
                   for p in self._points)