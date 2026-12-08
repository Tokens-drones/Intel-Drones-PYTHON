"""Obstáculos como cajas alineadas con los ejes del mundo (AABB).

Formato de entrada, pensado para exportarse desde Unity (Collider.bounds):
    [{"center": [x, y, z], "size": [sx, sy, sz]}, ...]      o      {"min": [...], "max": [...]}
Un edificio girado se aproxima con su caja envolvente (más grande, o sea conservadora).
"""
import json
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Box:
    lo: tuple        # esquina mínima (x, y, z)
    hi: tuple        # esquina máxima (x, y, z)

    @classmethod
    def from_center_size(cls, center, size):
        c, s = np.asarray(center, dtype=float), np.asarray(size, dtype=float)
        return cls(tuple((c - s / 2).tolist()), tuple((c + s / 2).tolist()))

    def inflate(self, m):
        """Caja agrandada m metros hacia todos lados (margen de seguridad)."""
        return Box(tuple(v - m for v in self.lo), tuple(v + m for v in self.hi))

    def contains(self, p):
        return all(lo <= x <= hi for lo, x, hi in zip(self.lo, p, self.hi))


def boxes_from_dicts(items):
    out = []
    for it in items:
        if "center" in it and "size" in it:
            out.append(Box.from_center_size(it["center"], it["size"]))
        elif "min" in it and "max" in it:
            out.append(Box(tuple(float(v) for v in it["min"]), tuple(float(v) for v in it["max"])))
        else:
            raise ValueError('cada obstáculo necesita "center" y "size", o "min" y "max"')
    return out


def load_obstacles(path):
    """Lee un archivo JSON con la lista de obstáculos (sin convertirla todavía a cajas)."""
    with open(path, encoding="utf-8") as f:
        items = json.load(f)
    boxes_from_dicts(items)                      # valida el formato
    return items


def segment_hits_box(a, b, box):
    """¿El segmento a-b toca la caja? (método de las losas; tocar el borde cuenta)."""
    a = np.asarray(a, dtype=float)
    d = np.asarray(b, dtype=float) - a
    t0, t1 = 0.0, 1.0
    for i in range(3):
        lo, hi = box.lo[i], box.hi[i]
        if abs(d[i]) < 1e-12:
            if a[i] < lo or a[i] > hi:
                return False
        else:
            ta, tb = (lo - a[i]) / d[i], (hi - a[i]) / d[i]
            if ta > tb:
                ta, tb = tb, ta
            t0, t1 = max(t0, ta), min(t1, tb)
            if t0 > t1:
                return False
    return True


def segment_clear(a, b, boxes):
    return not any(segment_hits_box(a, b, box) for box in boxes)