import time

from detections import best_detection
from geolocation import locate_bbox


class HubVision:
    """Visión real: misma interfaz que FakeVision (observe), alimentada con los mensajes
    "detections" que llegan por el hub. Así DroneAgent no sabe de dónde vienen los datos.

    - Cada mensaje se entrega UNA sola vez: la confirmación necesita fotogramas distintos,
      y contar dos veces el mismo no es confirmar.
    - observe() devuelve None si no llegó nada nuevo (distinto de "llegó un frame y no vi
      a nadie", que es (None, None)).
    - Una detección que no se puede ubicar en 3D (falta la pose de la cámara) se descarta.
    """

    def __init__(self, anchor="center", plane_y=0.0, max_age_s=1.0, clock=time.monotonic):
        self.anchor, self.plane_y, self.max_age_s, self.clock = anchor, plane_y, max_age_s, clock
        self._latest = {}                       # índice de dron -> (llegada, detección, posición)
        self.dropped_no_pose = 0
        self.dropped_stale = 0

    def push(self, drone_index, msg):
        det = best_detection(msg)
        if det is None:
            observation = (None, None)          # frame sin personas: evidencia de "no vi nada"
        else:
            est = locate_bbox(det.bounding_box, msg.get("frame"), msg.get("image_size"),
                              self.plane_y, self.anchor)
            if est is None:
                self.dropped_no_pose += 1
                return
            observation = (det, est)
        self._latest[drone_index] = (self.clock(), *observation)

    def observe(self, drone):
        item = self._latest.pop(drone.id, None)
        if item is None:
            return None
        arrived, det, est = item
        if self.clock() - arrived > self.max_age_s:
            self.dropped_stale += 1
            return None
        return det, est