import numpy as np
from control_config import ControlConfig
from goals import verify_point

CONFIRMED = "CONFIRMED"
DISCARDED = "DISCARDED"


class VerificationPolicy:
    """Decide el modo de un dron según la confianza. No guarda memoria ni envía mensajes:
    solo devuelve el evento ocurrido (CONFIRMED, DISCARDED o None)."""
    def __init__(self, cfg: ControlConfig):
        self.cfg = cfg

    def _on_station(self, drone):
        if drone.target_pos is None:
            return False
        return np.linalg.norm(drone.pos - verify_point(drone, self.cfg)) <= self.cfg.station_radius

    def _discard(self, drone):
        drone.mode = "SEARCH"
        drone.confirm_count = 0
        drone.verify_age = 0
        drone.verify_total = 0
        drone.target_pos = None

    def update(self, drone, detection):
        if drone.mode not in ("SEARCH", "VERIFY"):
            return None

        c = self.cfg
        conf = detection.confidence if detection else 0.0

        if conf >= c.high_conf:
            drone.confirm_count += 1
            if drone.confirm_count >= c.confirm_frames:
                drone.mode = "CONVERGE"
                return CONFIRMED
            drone.mode = "VERIFY"
        elif conf >= c.low_conf:
            drone.confirm_count = 0
            drone.mode = "VERIFY"
        else:
            drone.confirm_count = 0

        if drone.mode == "VERIFY":
            drone.verify_total += 1
            if self._on_station(drone):
                drone.verify_age += 1
            if drone.verify_age > c.verify_station_frames or drone.verify_total > c.verify_total_frames:
                self._discard(drone)
                return DISCARDED
        return None