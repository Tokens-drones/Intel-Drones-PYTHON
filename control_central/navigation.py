import numpy as np


def toward(pos, goal, speed, slow_radius=0.0):
    """Velocidad hacia goal. Si slow_radius > 0, frena linealmente dentro de ese radio."""
    d = goal - pos
    n = np.linalg.norm(d)
    if n == 0:
        return np.zeros(3)
    s = speed if (slow_radius <= 0 or n >= slow_radius) else speed * n / slow_radius
    return d / n * s


def clamp(v, max_speed):
    n = np.linalg.norm(v)
    return v if n <= max_speed else v / n * max_speed


def reached(pos, goal, tol):
    return np.linalg.norm(goal - pos) < tol