import numpy as np


def toward(pos, goal, speed):
    """Velocidad de módulo 'speed' apuntando de pos a goal."""
    d = goal - pos
    n = np.linalg.norm(d)
    return np.zeros(3) if n == 0 else d / n * speed


def clamp(v, max_speed):
    """Limita el módulo de v a max_speed."""
    n = np.linalg.norm(v)
    return v if n <= max_speed else v / n * max_speed


def reached(pos, goal, tol):
    return np.linalg.norm(goal - pos) < tol