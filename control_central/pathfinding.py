"""A* en una cuadrícula 3D de vóxeles, con obstáculos como cajas.

- Vecindad de 26 (diagonales incluidas), costo = distancia euclidiana real, heurística =
  distancia euclidiana al destino: admisible y consistente, así que la ruta es la más corta
  EN LA CUADRÍCULA.
- Después se "estira" la ruta (string pulling): se quitan los puntos intermedios mientras
  haya línea de vista libre, así no queda en zigzag de vóxeles. Esa prueba usa las cajas
  exactas (sin vóxeles).
- Margen de seguridad: los obstáculos se agrandan `margin` metros.
- Si no hay obstáculos o la línea recta está libre, no se corre A*.
"""
import heapq
import itertools
import math
from dataclasses import dataclass

import numpy as np

from obstacles import segment_clear

_NEIGHBORS = [(d, math.sqrt(sum(c * c for c in d)))
              for d in itertools.product((-1, 0, 1), repeat=3) if d != (0, 0, 0)]


@dataclass
class Path:
    points: list              # waypoints, del primero después del inicio hasta el destino
    length: float
    kind: str                 # "direct" (línea recta libre) o "astar"
    snapped: bool = False     # el destino estaba dentro de un obstáculo: se movió al punto libre más cercano
    expansions: int = 0


class GridPlanner:
    def __init__(self, boxes, voxel=2.0, margin=2.5, min_alt=3.0, max_alt=40.0,
                 search_margin=30.0, max_expansions=30000):
        self.voxel, self.margin = float(voxel), float(margin)
        self.min_alt, self.max_alt = float(min_alt), float(max_alt)
        self.search_margin, self.max_expansions = float(search_margin), int(max_expansions)
        self.inflated = [b.inflate(self.margin) for b in boxes]        # líneas de vista (exactas)
        pad = self.margin + self.voxel / 2.0                           # vóxeles: conservador
        self._blocked = set()
        for b in boxes:
            ranges = [range(math.ceil((lo - pad) / self.voxel), math.floor((hi + pad) / self.voxel) + 1)
                      for lo, hi in zip(b.lo, b.hi)]
            self._blocked.update(itertools.product(*ranges))

    # ------------------------------------------------------------ utilidades

    def _index(self, p):
        return tuple(int(round(float(c) / self.voxel)) for c in p)

    def _free_voxel(self, idx):
        y = idx[1] * self.voxel
        return self.min_alt <= y <= self.max_alt and idx not in self._blocked

    def point_free(self, p):
        return (self.min_alt <= p[1] <= self.max_alt
                and not any(b.contains(p) for b in self.inflated))

    def _nearest_free(self, idx, target, radius=8):
        for r in range(1, radius + 1):
            ring = [c for c in itertools.product(*[range(i - r, i + r + 1) for i in idx])
                    if max(abs(c[k] - idx[k]) for k in range(3)) == r and self._free_voxel(c)]
            if ring:
                return min(ring, key=lambda c: float(np.linalg.norm(np.array(c) * self.voxel - target)))
        return None

    # ------------------------------------------------------------ A*

    def _astar(self, s, e, h_weight=1.0):
        """Ruta de vóxeles de s a e, o None. h_weight=0 lo convierte en Dijkstra (para probar)."""
        v = self.voxel
        m = math.ceil(self.search_margin / v)
        lo = [min(a, b) - m for a, b in zip(s, e)]
        hi = [max(a, b) + m for a, b in zip(s, e)]

        def h(n):
            return h_weight * v * math.sqrt(sum((a - b) ** 2 for a, b in zip(n, e)))

        tie = itertools.count()
        heap = [(h(s), next(tie), s)]
        g, parent, closed = {s: 0.0}, {}, set()
        expansions = 0
        while heap:
            _, _, cur = heapq.heappop(heap)
            if cur in closed:
                continue
            if cur == e:
                path = [cur]
                while path[-1] in parent:
                    path.append(parent[path[-1]])
                return path[::-1], expansions, g[cur]
            closed.add(cur)
            expansions += 1
            if expansions > self.max_expansions:
                return None
            for (dx, dy, dz), step in _NEIGHBORS:
                n = (cur[0] + dx, cur[1] + dy, cur[2] + dz)
                if n in closed or any(n[k] < lo[k] or n[k] > hi[k] for k in range(3)):
                    continue
                if not self._free_voxel(n):
                    continue
                ng = g[cur] + step * v
                if ng < g.get(n, math.inf):
                    g[n], parent[n] = ng, cur
                    heapq.heappush(heap, (ng + h(n), next(tie), n))
        return None

    # ------------------------------------------------------------ API

    def plan(self, start, goal, smooth=True, snap_goal=True):
        """Ruta de `start` a `goal`, o None si no hay. `snap_goal`: si el destino queda dentro
        de un obstáculo, ir al punto libre más cercano en vez de rendirse."""
        a, g = np.asarray(start, dtype=float), np.asarray(goal, dtype=float)
        if self.point_free(g) and segment_clear(a, g, self.inflated):
            return Path([g], float(np.linalg.norm(g - a)), "direct")

        s, e = self._index(a), self._index(g)

        start_moved = False
        if not self._free_voxel(s):
            # El dron quedó dentro del margen de un obstáculo (lo empujó la separación, o la
            # estimación de posición tiene ruido): se sale por el vóxel libre más cercano.
            s = self._nearest_free(s, a, radius=math.ceil(self.margin / self.voxel) + 3)
            if s is None:
                return None
            start_moved = True

        exact_goal = self.point_free(g)           # el punto es libre aunque su vóxel (conservador) no lo sea
        snapped = False
        if not self._free_voxel(e):
            if not exact_goal and not snap_goal:
                return None
            e = self._nearest_free(e, g)
            if e is None:
                return None
            snapped = True
        result = self._astar(s, e)
        if result is None:
            return None
        idx_path, expansions, _ = result

        centers = [np.array(i, dtype=float) * self.voxel for i in idx_path]
        end_center = centers[-1]
        if exact_goal and (not snapped or segment_clear(end_center, g, self.inflated)):
            final, snapped = g, False             # se llega EXACTAMENTE a la meta
        else:
            final, snapped = end_center, True     # la meta estaba dentro de un obstáculo
        if snapped and not snap_goal:
            return None
        pts = [a] + (centers[:-1] if start_moved else centers[1:-1]) + [final]
        if smooth:
            out, i = [], 0
            while i < len(pts) - 1:
                j = len(pts) - 1
                while j > i + 1 and not segment_clear(pts[i], pts[j], self.inflated):
                    j -= 1
                out.append(pts[j])
                i = j
        else:
            out = pts[1:]
        chain = [a] + out
        length = sum(float(np.linalg.norm(q - p)) for p, q in zip(chain, chain[1:]))
        return Path(out, length, "astar", snapped, expansions)