def coverage_gaps(states):
    """Qué quedó sin revisar en SEARCH, por dron. `states`: lista de DroneState. Devuelve
    {id: {...}} solo con los drones que acortaron o saltaron algún carril.

    - skipped / points / fraction: waypoints saltados (carril completo sin cubrir).
    - adjusted / uncovered_m: carriles acortados por un obstáculo y cuántos metros de carril
      quedaron sin cubrir en total."""
    out = {}
    for s in states:
        if s.skipped or s.adjusted:
            out[s.id] = {
                "total": len(s.waypoints),
                "skipped": len(s.skipped),
                "fraction": len(s.skipped) / max(len(s.waypoints), 1),
                "points": [tuple(float(x) for x in s.waypoints[i]) for i in s.skipped],
                "adjusted": len(s.adjusted),
                "uncovered_m": float(sum(m for _, m in s.adjusted)),
            }
    return out


def format_gaps(gaps):
    """Texto de una línea por dron, para logs."""
    if not gaps:
        return "cobertura completa: ningún carril se acortó ni se saltó"
    lines = []
    for drone_id, g in sorted(gaps.items()):
        parts = []
        if g["adjusted"]:
            parts.append(f"carriles acortados: {g['adjusted']} ({g['uncovered_m']:.0f} m sin cubrir)")
        if g["skipped"]:
            parts.append(f"waypoints saltados: {g['skipped']} de {g['total']} ({g['fraction']:.0%})")
        lines.append(f"dron {drone_id}: " + ", ".join(parts))
    return "; ".join(lines)
