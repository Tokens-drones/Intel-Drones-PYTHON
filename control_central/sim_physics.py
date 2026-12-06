def integrate(states, dt):
    """Mueve cada dron según su velocidad. En producción lo hace Unity."""
    for s in states:
        s.pos = s.pos + s.vel * dt

#Solo para pruebas sin Unity. Cuando conectes Unity, este archivo deja de usarse.
