import numpy as np
from control_config import ControlConfig


def split_area(width, depth, n):
    strip = width / n
    return [(i * strip, (i + 1) * strip, 0.0, depth) for i in range(n)]


def lawnmower(x0, x1, z0, z1, alt, spacing):
    """Zigzag con carriles centrados en cada franja: no se repiten líneas en los bordes."""
    pts, flip = [], False
    for x in np.arange(x0 + spacing / 2, x1, spacing):
        zs = (z1, z0) if flip else (z0, z1)
        pts += [np.array([x, alt, zs[0]]), np.array([x, alt, zs[1]])]
        flip = not flip
    return pts


def plan_coverage(n, width, depth, cfg: ControlConfig):
    plans = []
    for i, (x0, x1, z0, z1) in enumerate(split_area(width, depth, n)):
        alt = cfg.base_alt + cfg.alt_step * i
        plans.append(lawnmower(x0, x1, z0, z1, alt, cfg.lane_spacing))
    return plans