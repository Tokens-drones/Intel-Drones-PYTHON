import numpy as np


def converge_slot(drone, n_drones, cfg):
    """Punto de espera de este dron en un círculo alrededor del objetivo."""
    t = drone.target_pos
    angle = 2 * np.pi * drone.id / n_drones
    return np.array([
        t[0] + cfg.converge_radius * np.cos(angle),
        t[1] + cfg.converge_height,
        t[2] + cfg.converge_radius * np.sin(angle),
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
        t = drone.target_pos
        return np.array([t[0], t[1] + cfg.verify_height + drone.id, t[2]])
    if drone.mode == "CONVERGE":
        return converge_slot(drone, n_drones, cfg)
    return None