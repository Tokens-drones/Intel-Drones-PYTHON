import numpy as np
from config import ControlConfig
from separation import separation_vector
from navigation import toward, clamp, reached


class SwarmController:
    def __init__(self, cfg: ControlConfig):
        self.cfg = cfg

    def _advance_waypoint(self, drone):
        """Pasa al siguiente waypoint si ya llegó al actual."""
        if drone.wp_i < len(drone.waypoints) and reached(
            drone.pos, drone.waypoints[drone.wp_i], self.cfg.wp_tol
        ):
            drone.wp_i += 1

    def command(self, drone, others):
        """Devuelve la velocidad deseada, o None si el dron está en MANUAL."""
        if drone.mode == "MANUAL":
            return None

        self._advance_waypoint(drone)
        if drone.wp_i >= len(drone.waypoints):
            return np.zeros(3)   # sector terminado

        c = self.cfg
        v = toward(drone.pos, drone.waypoints[drone.wp_i], c.speed)
        v += separation_vector(drone, others, c.sep_radius, c.sep_swirl) * c.speed * c.sep_weight
        return clamp(v, c.speed)