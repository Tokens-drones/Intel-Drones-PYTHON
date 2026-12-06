from dataclasses import dataclass, field
from typing import Optional
import numpy as np


@dataclass
class DroneState:
    id: int
    pos: np.ndarray = field(default_factory=lambda: np.zeros(3))
    vel: np.ndarray = field(default_factory=lambda: np.zeros(3))
    mode: str = "SEARCH"    # SEARCH | VERIFY | CONVERGE | MANUAL
    waypoints: list = field(default_factory=list)
    wp_i: int = 0
    confirm_count: int = 0
    verify_age: int = 0       # frames en posición dentro de VERIFY
    verify_total: int = 0     # frames totales en VERIFY (incluye traslado)
    target_pos: Optional[np.ndarray] = None   # posición 3D estimada del objetivo