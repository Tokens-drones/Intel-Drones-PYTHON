import numpy as np


def separation_vector(me, others, radius):
    """Vector que aleja a 'me' de los drones que estén dentro de 'radius'."""
    v = np.zeros(3)
    for o in others:
        d = me.pos - o.pos
        dist = np.linalg.norm(d)
        if 0 < dist < radius:
            v += d / dist * (radius - dist) / radius
    return v