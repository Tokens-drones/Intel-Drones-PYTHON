import numpy as np
from messages import TARGET_CONFIRMED, TARGET_REJECTED


def _reset_verification(state):
    state.confirm_count = 0
    state.verify_age = 0.0
    state.verify_total = 0.0
    state.verify_t = None


def apply_message(state, zones, msg):
    """Cómo reacciona un dron a un mensaje de otro. Modifica su estado y su memoria local."""
    if msg.sender == state.id:
        return

    if msg.kind == TARGET_REJECTED:
        zones.add(msg.pos)                   # aprende que ahí no hay nada
        if state.mode == "VERIFY" and state.target_pos is not None and zones.contains(state.target_pos):
            state.mode = "SEARCH"            # estaba verificando lo mismo: lo abandona
            state.target_pos = None
            _reset_verification(state)

    elif msg.kind == TARGET_CONFIRMED and state.mode in ("SEARCH", "VERIFY"):
        state.mode = "CONVERGE"              # un compañero lo confirmó: voy hacia allá
        state.target_pos = np.array(msg.pos, dtype=float)
        _reset_verification(state)