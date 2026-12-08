import numpy as np

from obstacles import segment_clear, slide_along
from pathfinding import GridPlanner


class _Route:
    def __init__(self, goal, points, origin, snapped=False):
        self.goal, self.points, self.origin, self.snapped = goal, points, origin, snapped
        self.idx = 0                         # punto de la ruta al que va el dron


def _distance_to_segment(p, a, b):
    ab = b - a
    n = float(ab @ ab)
    t = 0.0 if n == 0 else min(1.0, max(0.0, float((p - a) @ ab) / n))
    return float(np.linalg.norm(p - (a + t * ab)))


class Navigator:
    """Lleva la ruta de cada dron hacia su meta, rodeando obstáculos.
    Guarda una ruta por dron y solo planea de nuevo si la meta cambió o el dron se salió.
    Si la línea recta está libre, la ruta es solo la meta (no se corre A*)."""

    def __init__(self, cfg, boxes):
        self.cfg = cfg
        self.planner = GridPlanner(boxes, cfg.nav_voxel, cfg.nav_margin, cfg.nav_min_alt,
                                   cfg.nav_max_alt, cfg.nav_search_margin)
        self._routes = {}                    # id del dron -> _Route
        self.plans = 0                       # cuántas veces se planeó (para métricas)
        self.unreachable = 0                 # cuántas metas resultaron inalcanzables

    def _plan(self, drone, goal):
        # En SEARCH un waypoint dentro de un obstáculo no se persigue: se salta. En VERIFY y
        # CONVERGE sí se va al punto libre más cercano.
        path = self.planner.plan(drone.pos, goal, snap_goal=(drone.mode != "SEARCH"))
        self.plans += 1
        origin = np.array(drone.pos, dtype=float)
        if path is None:
            self.unreachable += 1
            route = _Route(goal.copy(), None, origin)
        else:
            route = _Route(goal.copy(), [np.array(p, dtype=float) for p in path.points], origin, path.snapped)
        self._routes[drone.id] = route
        return route

    def can_reach(self, pos, goal):
        """¿Hay ruta de `pos` a `goal` sin entrar a un obstáculo? (no modifica las rutas guardadas)"""
        return self.planner.plan(np.asarray(pos, dtype=float), np.asarray(goal, dtype=float),
                                 snap_goal=False) is not None

    def keep_clear(self, pos, v, band=0.5):
        """Quita de `v` (p. ej. la separación entre drones, que no ve obstáculos) la parte que
        empujaría al dron hacia dentro del margen de seguridad de un obstáculo."""
        zone = [b.inflate(band) for b in self.planner.inflated]
        return slide_along(np.asarray(pos, dtype=float), v, zone)

    def _shift_goal(self, drone, route, goal):
        """La meta se movió poco (estimación nueva del objetivo): se corrige el último punto."""
        prev = route.points[-2] if len(route.points) > 1 else np.asarray(drone.pos, dtype=float)
        if (not route.snapped and self.planner.point_free(goal)
                and segment_clear(prev, goal, self.planner.inflated)):
            route.points[-1], route.goal = goal.copy(), goal.copy()
            return route
        return self._plan(drone, goal)

    def next_point(self, drone, goal):
        """(punto al que apuntar, ¿es el último de la ruta?) o None si la meta es inalcanzable."""
        goal = np.asarray(goal, dtype=float)
        pos = np.asarray(drone.pos, dtype=float)
        route = self._routes.get(drone.id)
        moved = None if route is None else float(np.linalg.norm(route.goal - goal))
        if route is None or moved > self.cfg.nav_replan_dist:
            route = self._plan(drone, goal)
        elif route.points is not None and moved > 1e-6:
            route = self._shift_goal(drone, route, goal)
        if route.points is None:
            return None

        while route.idx < len(route.points) - 1 and np.linalg.norm(pos - route.points[route.idx]) < self.cfg.nav_reach_tol:
            route.idx += 1
        prev = route.points[route.idx - 1] if route.idx > 0 else route.origin
        if _distance_to_segment(pos, prev, route.points[route.idx]) > self.cfg.nav_deviate_dist:
            route = self._plan(drone, goal)                      # lo sacaron de la ruta (separación, etc.)
            if route.points is None:
                return None
        return route.points[route.idx], route.idx == len(route.points) - 1