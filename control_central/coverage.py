import json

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


def convex_hull(points):
    """Envolvente convexa (Andrew, monotone chain) de puntos (x, z). Devuelve los vértices en
    orden. Así `polygon` puede ser cualquier nube de puntos del terreno: se usa su envolvente."""
    pts = sorted({(float(x), float(z)) for x, z in points})
    if len(pts) < 3:
        raise ValueError("el polígono necesita al menos 3 puntos distintos")

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    half = []
    for seq in (pts, pts[::-1]):
        h = []
        for p in seq:
            while len(h) >= 2 and cross(h[-2], h[-1], p) <= 0:
                h.pop()
            h.append(p)
        half.append(h[:-1])
    hull = half[0] + half[1]
    if len(hull) < 3:
        raise ValueError("el polígono es degenerado (todos los puntos en una línea)")
    return hull


def load_polygon(path):
    """Lee un JSON con [[x, z], ...] en metros, o {"polygon": [[x, z], ...]} (lo que exporta
    el menú Tokens de Unity)."""
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    pts = data["polygon"] if isinstance(data, dict) else data
    return convex_hull(pts)


def _z_extent(hull, x):
    """Intervalo [z0, z1] de la recta vertical en `x` dentro del polígono convexo, o None."""
    zs = []
    for (xa, za), (xb, zb) in zip(hull, hull[1:] + hull[:1]):
        if min(xa, xb) <= x <= max(xa, xb):
            if xa == xb:
                zs += [za, zb]
            else:
                zs.append(za + (zb - za) * (x - xa) / (xb - xa))
    return (min(zs), max(zs)) if zs else None


def polygon_lanes(hull, spacing, min_len=1.0):
    """Carriles paralelos a Z cada `spacing` m, recortados al polígono: [(x, z0, z1), ...]."""
    xmin, xmax = min(p[0] for p in hull), max(p[0] for p in hull)
    lanes = []
    for x in np.arange(xmin + spacing / 2, xmax, spacing):
        ext = _z_extent(hull, float(x))
        if ext and ext[1] - ext[0] >= min_len:
            lanes.append((float(x), ext[0], ext[1]))
    return lanes


def split_lanes(lanes, n):
    """Reparte los carriles en n grupos contiguos con un recorrido total parecido (en un
    terreno que no es rectangular, franjas de igual ancho no son igual de trabajo)."""
    total = sum(z1 - z0 for _, z0, z1 in lanes)
    groups, done = [[] for _ in range(n)], 0.0
    for lane in lanes:
        length = lane[2] - lane[1]
        groups[min(n - 1, int((done + length / 2) / (total / n)))].append(lane)
        done += length
    if any(not g for g in groups):
        raise ValueError(f"el polígono es muy pequeño para {n} drones con este espaciado de carriles")
    return groups


def plan_polygon(n, hull, cfg: ControlConfig):
    plans = []
    for i, group in enumerate(split_lanes(polygon_lanes(hull, cfg.lane_spacing), n)):
        alt = cfg.base_alt + cfg.alt_step * i
        pts, flip = [], False
        for x, z0, z1 in group:
            zs = (z1, z0) if flip else (z0, z1)
            pts += [np.array([x, alt, zs[0]]), np.array([x, alt, zs[1]])]
            flip = not flip
        plans.append(pts)
    return plans


def plan_coverage(n, width, depth, cfg: ControlConfig, origin=(0.0, 0.0), polygon=None):
    """Rectángulo (width x depth desde origin) o, con `polygon` ([(x, z), ...] en metros), un
    terreno cualquiera: los carriles se recortan a su envolvente convexa y width/depth/origin
    se ignoran."""
    if polygon is not None:
        return plan_polygon(n, convex_hull(polygon), cfg)
    plans = []
    for i, (x0, x1, z0, z1) in enumerate(split_area(width, depth, n, origin)):
        alt = cfg.base_alt + cfg.alt_step * i
        plans.append(lawnmower(x0, x1, z0, z1, alt, cfg.lane_spacing))
    return plans