from dataclasses import dataclass


@dataclass(frozen=True)
class ControlConfig:
    speed: float = 3.0          # m/s, velocidad máxima
    sep_radius: float = 6.0     # m, distancia mínima deseada entre drones
    sep_weight: float = 1.5     # peso de la separación frente a ir al waypoint
    sep_swirl: float = 0.6      # empuje lateral para evitar deadlock frontal
    wp_tol: float = 1.0         # m, radio para considerar waypoint alcanzado
    slow_radius: float = 4.0    # m, desde aquí el dron frena al acercarse a VERIFY/CONVERGE
    dt: float = 0.1             # s por tick (solo simulación offline)
    base_alt: float = 10.0      # m, altitud del dron 0
    alt_step: float = 4.0       # m, diferencia de altitud entre drones
    lane_spacing: float = 5.0   # m, separación entre pasadas del zigzag

    # verificación de detecciones
    low_conf: float = 0.30          # piso del detector de Santiago
    high_conf: float = 0.75         # confianza para confirmar (ajustar con pruebas)
    confirm_frames: int = 2         # detecciones altas seguidas para confirmar
    verify_station_s: float = 3.0   # s EN POSICIÓN sin confirmar antes de descartar
    verify_total_s: float = 25.0    # s máximos en VERIFY (incluye el traslado)
    station_radius: float = 2.0     # m, distancia al punto de verificación para "estar en posición"
    reject_radius: float = 8.0      # m, radio alrededor de un objetivo descartado que se ignora
    vision_stale_s: float = 2.0     # s en VERIFY sin datos de visión antes de contarlos como "no vi nada"
    
    # movimiento en VERIFY y CONVERGE
    verify_height: float = 5.0      # m sobre el objetivo al verificar (+1 m por id)
    converge_radius: float = 5.0    # m, radio mínimo del círculo de espera (crece con más drones)
    converge_height: float = 6.0    # m sobre el objetivo al converger

    # navegación con obstáculos (A* 3D)
    nav_voxel: float = 2.0          # m, tamaño del vóxel de la cuadrícula
    nav_margin: float = 2.5         # m, distancia mínima a un obstáculo (radio del dron + holgura)
    nav_min_alt: float = 3.0        # m, altitud mínima de vuelo
    nav_max_alt: float = 40.0       # m, altitud máxima de vuelo
    nav_search_margin: float = 30.0 # m, cuánto se aleja A* del rectángulo inicio-destino para rodear
    nav_reach_tol: float = 1.5      # m, para dar por alcanzado un punto intermedio de la ruta
    nav_replan_dist: float = 1.5    # m, el destino se movió tanto: planear de nuevo
    repair_lanes: bool = True       # waypoint inalcanzable de SEARCH: acortar el carril en vez de saltarlo
    lane_repair_step: float = 2.0   # m entre los puntos que se prueban al acortar un carril
    nav_deviate_dist: float = 4.0   # m, el dron se salió tanto de la ruta: planear de nuevo