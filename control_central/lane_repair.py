import numpy as np

from coverage import lane_partner


def shorten_lane(navigator, drone, index, step):
    """El waypoint `index` de SEARCH es inalcanzable (dentro de un obstáculo, o sin ruta): lo
    mueve a lo largo de su carril, hacia el otro extremo, hasta el primer punto libre y
    alcanzable. Así el dron cubre el carril hasta el obstáculo en vez de perderlo entero.

    Devuelve (punto nuevo, metros que se acortó el carril) o None si no queda ningún punto del
    carril al que se pueda llegar (carril bloqueado por completo)."""
    partner = lane_partner(index, len(drone.waypoints))
    if partner is None:
        return None
    a = np.asarray(drone.waypoints[index], dtype=float)
    b = np.asarray(drone.waypoints[partner], dtype=float)
    length = float(np.linalg.norm(b - a))
    if length < 1e-9:
        return None
    direction = (b - a) / length
    for k in range(1, int(length // step) + 1):
        moved = k * step
        p = a + direction * moved
        if navigator.planner.point_free(p) and navigator.can_reach(drone.pos, p):
            return p, moved
    return None
