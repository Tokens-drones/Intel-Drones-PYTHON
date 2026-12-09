import numpy as np
from control_config import ControlConfig


def split_area(width, depth, n, origin=(0.0, 0.0)):
    """Franjas a lo largo de X. `origin` = (x, z) de la esquina del área en el mundo."""
    ox, oz = origin
    strip = width / n
    return [(ox + i * strip, ox + (i + 1) * strip, oz, oz + depth) for i in range(n)]


def lawnmower(x0, x1, z0, z1, alt, spacing):
    """Zigzag con carriles centrados en cada franja: no se repiten líneas en los bordes."""
    pts, flip = [], False
    for x in np.arange(x0 + spacing / 2, x1, spacing):
        zs = (z1, z0) if flip else (z0, z1)
        pts += [np.array([x, alt, zs[0]]), np.array([x, alt, zs[1]])]
        flip = not flip
    return pts


def lane_partner(i, n):
    """Índice del otro extremo del mismo carril: `lawnmower` genera los waypoints de dos en dos
    (inicio y fin de cada carril). None si el carril quedó incompleto."""
    j = i ^ 1
    return j if j < n else None


def plan_coverage(n, width, depth, cfg: ControlConfig, origin=(0.0, 0.0)):
    plans = []
    for i, (x0, x1, z0, z1) in enumerate(split_area(width, depth, n, origin)):
        alt = cfg.base_alt + cfg.alt_step * i
        plans.append(lawnmower(x0, x1, z0, z1, alt, cfg.lane_spacing))
    return plans