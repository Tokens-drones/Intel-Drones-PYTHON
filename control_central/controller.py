import logging

import numpy as np
from control_config import ControlConfig
from separation import separation_vector
from navigation import toward, clamp, reached
from goals import goal_for
from lane_repair import shorten_lane


log = logging.getLogger("control.coverage")


class SwarmController:
    def __init__(self, cfg: ControlConfig, navigator=None):
        self.cfg = cfg
        self.navigator = navigator           # None = línea recta, sin obstáculos

    def _advance_waypoint(self, drone):
        if drone.wp_i < len(drone.waypoints) and reached(
            drone.pos, drone.waypoints[drone.wp_i], self.cfg.wp_tol
        ):
            drone.wp_i += 1

    def _skip_waypoint(self, drone):
        """Waypoint de SEARCH inalcanzable. Primero se intenta acortar su carril hasta el punto
        alcanzable más cercano (se cubre todo menos lo que está dentro del obstáculo); si el carril
        entero está bloqueado, se salta. En los dos casos queda constancia: esa parte del área
        queda sin revisar."""
        if drone.wp_i < len(drone.waypoints) and self.cfg.repair_lanes and self.navigator is not None:
            repaired = shorten_lane(self.navigator, drone, drone.wp_i, self.cfg.lane_repair_step)
            if repaired is not None:
                point, metres = repaired
                drone.adjusted.append((drone.wp_i, metres))
                log.warning("dron %s: waypoint %d/%d inalcanzable; se acorta el carril %.1f m (esa parte queda sin cubrir)",
                            drone.id, drone.wp_i + 1, len(drone.waypoints), metres)
                drone.waypoints[drone.wp_i] = point
                return
        if drone.wp_i < len(drone.waypoints):
            drone.skipped.append(drone.wp_i)
            p = drone.waypoints[drone.wp_i]
            log.warning("dron %s: waypoint %d/%d (%.1f, %.1f, %.1f) inalcanzable; se salta y esa zona queda sin cubrir",
                        drone.id, drone.wp_i + 1, len(drone.waypoints), p[0], p[1], p[2])
        drone.wp_i += 1

    def _aim(self, drone, goal):
        """(punto al que apuntar, ¿es el final?). aim None = no hay a dónde ir."""
        if goal is None:
            return None, True
        if self.navigator is None:
            return goal, True
        route = self.navigator.next_point(drone, goal)
        if route is None:
            if drone.mode == "SEARCH":
                self._skip_waypoint(drone)   # inalcanzable (dentro de un obstáculo, o sin ruta)
            return None, True
        return route

    def command(self, drone, others):
        """Velocidad deseada, o None si el dron está en MANUAL."""
        if drone.mode == "MANUAL":
            return None

        c = self.cfg
        if drone.mode == "SEARCH":
            self._advance_waypoint(drone)

        aim, is_last = self._aim(drone, goal_for(drone, len(others) + 1, c))
        hovering = aim is None or (
            drone.mode != "SEARCH" and is_last and reached(drone.pos, aim, c.wp_tol)
        )
        if hovering:
            v = np.zeros(3)
        else:
            # frena al acercarse al punto final; en SEARCH no, para no frenar en cada waypoint,
            # y tampoco en los puntos intermedios de una ruta
            slow = c.slow_radius if (drone.mode != "SEARCH" and is_last) else 0.0
            v = toward(drone.pos, aim, c.speed, slow)
        sep = separation_vector(drone, others, c.sep_radius, c.sep_swirl) * c.speed * c.sep_weight
        if self.navigator is not None:
            sep = self.navigator.keep_clear(drone.pos, sep)    # la separación no empuja contra edificios
        v = v + sep
        return clamp(v, c.speed)