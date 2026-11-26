from config import ControlConfig


class VerificationPolicy:
    def __init__(self, cfg: ControlConfig):
        self.cfg = cfg

    def _reset(self, drone):
        drone.mode = "SEARCH"
        drone.confirm_count = 0
        drone.verify_age = 0

    def update(self, drone, detection):
        """Actualiza el modo del dron según la detección (o None si no vio nada)."""
        if drone.mode not in ("SEARCH", "VERIFY"):
            return   # MANUAL y CONVERGE no se tocan

        c = self.cfg
        conf = detection.confidence if detection else 0.0

        if conf >= c.high_conf:
            drone.confirm_count += 1
            if drone.confirm_count >= c.confirm_frames:
                drone.mode = "CONVERGE"
                return
            drone.mode = "VERIFY"
        elif conf >= c.low_conf:
            drone.confirm_count = 0
            drone.mode = "VERIFY"
        else:
            drone.confirm_count = 0

        if drone.mode == "VERIFY":
            drone.verify_age += 1
            if drone.verify_age > c.verify_max_frames:
                self._reset(drone)