from dataclasses import dataclass


@dataclass(frozen=True)
class Detection:
    cls: str
    confidence: float
    bounding_box: tuple


def best_detection(msg, target_class="person"):
    """Toma el mensaje de visión y devuelve la mejor detección de la clase
    objetivo, o None si no hay ninguna."""
    candidates = [
        Detection(d.get("class", target_class), d["confidence"], tuple(d["bounding_box"]))
        for d in msg.get("detections", [])
        if d.get("class", target_class) == target_class
    ]
    return max(candidates, key=lambda d: d.confidence) if candidates else None