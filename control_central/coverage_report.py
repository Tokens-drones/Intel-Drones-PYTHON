def coverage_gaps(states):
    """Resumen de los waypoints de SEARCH que se saltaron, por dron (para saber qué quedó
    sin revisar). `states`: lista de DroneState. Devuelve {id: {...}} solo con los drones
    que saltaron al menos un waypoint."""
    out = {}
    for s in states:
        if s.skipped:
            out[s.id] = {
                "total": len(s.waypoints),
                "skipped": len(s.skipped),
                "fraction": len(s.skipped) / max(len(s.waypoints), 1),
                "points": [tuple(float(x) for x in s.waypoints[i]) for i in s.skipped],
            }
    return out


def format_gaps(gaps):
    """Texto de una línea por dron, para logs."""
    if not gaps:
        return "cobertura completa: no se saltó ningún waypoint"
    lines = []
    for drone_id, g in sorted(gaps.items()):
        lines.append(f"dron {drone_id}: {g['skipped']} de {g['total']} waypoints sin cubrir ({g['fraction']:.0%})")
    return "; ".join(lines)
