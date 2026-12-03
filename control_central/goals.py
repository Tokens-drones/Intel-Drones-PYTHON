import numpy as np


def verify_point(drone, cfg):
    """Punto sobre el objetivo desde donde se verifica (+1 m de altura por id)."""
    t = drone.target_pos
    return np.array([t[0], t[1] + cfg.verify_height + drone.id, t[2]])


def converge_slot(drone, n_drones, cfg):
    """Punto de espera de este dron en un círculo alrededor del objetivo.
    El radio crece con n_drones para que vecinos queden a >= sep_radius."""
    t = drone.target_pos
    radius = cfg.converge_radius
    if n_drones > 1:
        radius = max(radius, cfg.sep_radius / (2 * np.sin(np.pi / n_drones)))
    angle = 2 * np.pi * drone.id / n_drones
    return np.array([
        t[0] + radius * np.cos(angle),
        t[1] + cfg.converge_height,
        t[2] + radius * np.sin(angle),
    ])


def goal_for(drone, n_drones, cfg):
    """Punto al que debe ir el dron según su modo, o None si no tiene meta."""
    if drone.mode == "SEARCH":
        if drone.wp_i < len(drone.waypoints):
            return drone.waypoints[drone.wp_i]
        return None
    if drone.target_pos is None:
        return None
    if drone.mode == "VERIFY":
        return verify_point(drone, cfg)
    if drone.mode == "CONVERGE":
        return converge_slot(drone, n_drones, cfg)
    return None