import numpy as np


def separation_vector(me, others, radius, swirl=0.0):
    """Vector que aleja a 'me' de los drones dentro de 'radius'.
    'swirl' agrega una componente lateral (plano XZ) para romper simetrías."""
    v = np.zeros(3)
    for o in others:
        d = me.pos - o.pos
        dist = np.linalg.norm(d)
        if dist >= radius:
            continue
        if dist == 0:
            # misma posición exacta: desempata por id para que se vayan en sentidos opuestos
            direction = np.array([1.0, 0.0, 0.0]) * (1.0 if me.id < o.id else -1.0)
        else:
            direction = d / dist
        push = direction * (radius - dist) / radius
        lateral = np.array([push[2], 0.0, -push[0]])
        v += push + swirl * lateral
    return v