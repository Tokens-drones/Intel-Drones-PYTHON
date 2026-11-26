def share_confirmed_target(states):
    """Si algún dron confirmó el objetivo, los demás (no MANUAL) convergen a él."""
    confirmed = [s for s in states if s.mode == "CONVERGE" and s.target_pos is not None]
    if not confirmed:
        return
    target = confirmed[0].target_pos
    for s in states:
        if s.mode in ("SEARCH", "VERIFY"):
            s.mode = "CONVERGE"
            s.target_pos = target.copy()
            s.confirm_count = 0
            s.verify_age = 0