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
    adjusted: list = field(default_factory=list)  # (índice, metros) de carriles que se acortaron por un obstáculo
    skipped: list = field(default_factory=list)   # índices de waypoints de SEARCH que se saltaron por inalcanzables
    confirm_count: int = 0
    verify_age: float = 0.0   # segundos en posición dentro de VERIFY
    verify_total: float = 0.0 # segundos totales en VERIFY (incluye traslado)
    verify_t: Optional[float] = None   # instante de la última actualización en VERIFY
    target_pos: Optional[np.ndarray] = None   # posición 3D estimada del objetivo