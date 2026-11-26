import numpy as np
from config import ControlConfig


def split_area(width, depth, n):
    """Divide el área en n franjas a lo largo de X.
    Devuelve una lista de (x0, x1, z0, z1)."""
    strip = width / n
    return [(i * strip, (i + 1) * strip, 0.0, depth) for i in range(n)]


def lawnmower(x0, x1, z0, z1, alt, spacing):
    """Waypoints en zigzag dentro de un sector rectangular."""
    pts, flip = [], False
    for x in np.arange(x0, x1 + 1e-6, spacing):
        zs = (z1, z0) if flip else (z0, z1)
        pts += [np.array([x, alt, zs[0]]), np.array([x, alt, zs[1]])]
        flip = not flip
    return pts


def plan_coverage(n, width, depth, cfg: ControlConfig):
    """Una lista de waypoints por dron, cada uno en su sector y altitud."""
    plans = []
    for i, (x0, x1, z0, z1) in enumerate(split_area(width, depth, n)):
        alt = cfg.base_alt + cfg.alt_step * i
        plans.append(lawnmower(x0, x1, z0, z1, alt, cfg.lane_spacing))
    return plans