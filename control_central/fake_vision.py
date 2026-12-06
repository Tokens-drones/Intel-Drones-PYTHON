from dataclasses import dataclass
import numpy as np
from detections import Detection


@dataclass(frozen=True)
class FakeTarget:
    pos: np.ndarray
    max_conf: float = 0.95   # confianza a distancia 0. Un señuelo usa un valor bajo (ej. 0.5)


class FakeVision:
    """Sustituye al nodo de visión: la confianza baja linealmente con la distancia."""
    def __init__(self, targets, detect_range=40.0, floor=0.30):
        self.targets, self.range, self.floor = targets, detect_range, floor

    def observe(self, drone):
        """Devuelve (Detection, posición estimada) o (None, None)."""
        best, best_pos = None, None
        for t in self.targets:
            dist = np.linalg.norm(drone.pos - t.pos)
            conf = t.max_conf * (1 - dist / self.range)
            if conf >= self.floor and (best is None or conf > best.confidence):
                best, best_pos = Detection("person", conf, (0, 0, 0, 0)), t.pos
        return best, best_pos