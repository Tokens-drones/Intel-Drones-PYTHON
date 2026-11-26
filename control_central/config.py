from dataclasses import dataclass


@dataclass(frozen=True)
class ControlConfig:
    speed: float = 3.0          # m/s, velocidad máxima
    sep_radius: float = 6.0     # m, distancia mínima deseada entre drones
    sep_weight: float = 1.5     # peso de la separación frente a ir al waypoint
    wp_tol: float = 1.0         # m, radio para considerar waypoint alcanzado
    dt: float = 0.1             # s por tick (solo simulación offline)
    base_alt: float = 10.0      # m, altitud del dron 0
    alt_step: float = 4.0       # m, diferencia de altitud entre drones
    lane_spacing: float = 5.0   # m, separación entre pasadas del zigzag
    sep_swirl: float = 0.6      # empuje lateral para evitar deadlock frontal
    low_conf: float = 0.30          # piso del detector de Santiago
    high_conf: float = 0.75         # confianza para confirmar (ajustar con pruebas)
    confirm_frames: int = 2         # detecciones altas seguidas para confirmar
    verify_max_frames: int = 30     # frames máximos en VERIFY antes de descartar