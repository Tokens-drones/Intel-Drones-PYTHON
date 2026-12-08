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
        drone.verify_age = 0.0
        drone.verify_total = 0.0
        drone.verify_t = None
        drone.target_pos = None

    def update(self, drone, detection, now):
        """`now`: instante actual en segundos. Los límites de VERIFY se miden en tiempo, no en
        cuadros de cámara, para que no dependan de los fps del detector."""
        if drone.mode not in ("SEARCH", "VERIFY"):
            return None

        c = self.cfg
        was_verify = drone.mode == "VERIFY"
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
            dt = now - drone.verify_t if (was_verify and drone.verify_t is not None) else 0.0
            drone.verify_t = now
            drone.verify_total += dt
            if self._on_station(drone):
                drone.verify_age += dt
            if drone.verify_age > c.verify_station_s or drone.verify_total > c.verify_total_s:
                self._discard(drone)
                return DISCARDED
        return None