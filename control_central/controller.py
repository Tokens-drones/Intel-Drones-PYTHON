import numpy as np
from control_config import ControlConfig
from separation import separation_vector
from navigation import toward, clamp, reached
from goals import goal_for


class SwarmController:
    def __init__(self, cfg: ControlConfig):
        self.cfg = cfg

    def _advance_waypoint(self, drone):
        if drone.wp_i < len(drone.waypoints) and reached(
            drone.pos, drone.waypoints[drone.wp_i], self.cfg.wp_tol
        ):
            drone.wp_i += 1

    def command(self, drone, others):
        """Velocidad deseada, o None si el dron está en MANUAL."""
        if drone.mode == "MANUAL":
            return None

        c = self.cfg
        if drone.mode == "SEARCH":
            self._advance_waypoint(drone)

        goal = goal_for(drone, len(others) + 1, c)
        hovering = goal is None or (
            drone.mode != "SEARCH" and reached(drone.pos, goal, c.wp_tol)
        )
        if hovering:
            v = np.zeros(3)
        else:
            # frena al acercarse a puntos finales; en SEARCH no, para no frenar en cada waypoint
            slow = c.slow_radius if drone.mode != "SEARCH" else 0.0
            v = toward(drone.pos, goal, c.speed, slow)
        v = v + separation_vector(drone, others, c.sep_radius, c.sep_swirl) * c.speed * c.sep_weight
        return clamp(v, c.speed)