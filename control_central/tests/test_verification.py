from control_config import ControlConfig
from state import DroneState
from detections import Detection, best_detection
from verification import VerificationPolicy
CFG = ControlConfig()
def det(conf): return Detection("person", conf, (0, 0, 10, 10))


class T:
    """Reloj de prueba: cada llamada a update() ocurre `dt` segundos después de la anterior."""
    def __init__(self, policy, dt=0.1):
        self.p, self.dt, self.now = policy, dt, 0.0

    def update(self, drone, detection):
        self.now += self.dt
        return self.p.update(drone, detection, self.now)

def test_high_confidence_needs_two_frames_to_converge():
    p, d = T(VerificationPolicy(CFG)), DroneState(id=0)
    p.update(d, det(0.9)); assert d.mode == "VERIFY"
    p.update(d, det(0.9)); assert d.mode == "CONVERGE"
def test_low_confidence_enters_verify():
    p, d = T(VerificationPolicy(CFG)), DroneState(id=0)
    p.update(d, det(0.5)); assert d.mode == "VERIFY"
def test_below_floor_is_ignored():
    p, d = T(VerificationPolicy(CFG)), DroneState(id=0)
    p.update(d, det(0.2)); assert d.mode == "SEARCH"
def test_confirmations_must_be_consecutive():
    p, d = T(VerificationPolicy(CFG)), DroneState(id=0)
    p.update(d, det(0.9)); p.update(d, det(0.5)); assert d.confirm_count == 0
    p.update(d, det(0.9)); assert d.mode == "VERIFY"
def test_verify_is_discarded_after_too_long():
    p, d = T(VerificationPolicy(CFG)), DroneState(id=0)
    p.update(d, det(0.5))
    for _ in range(int(CFG.verify_total_s / 0.1) + 2): p.update(d, None)
    assert d.mode == "SEARCH"
def test_manual_mode_is_never_changed():
    p, d = T(VerificationPolicy(CFG)), DroneState(id=0, mode="MANUAL")
    p.update(d, det(0.95)); assert d.mode == "MANUAL"
def test_best_detection_picks_highest_confidence():
    msg = {"detections": [{"confidence": 0.6, "bounding_box": [0,0,1,1]}, {"confidence": 0.9, "bounding_box": [2,2,3,3]}]}
    assert best_detection(msg).confidence == 0.9
    assert best_detection({"detections": []}) is None


def test_timeout_counts_only_frames_on_station():
    from goals import verify_point
    import numpy as np
    p = T(VerificationPolicy(CFG))
    d = DroneState(id=0, target_pos=np.array([10.0, 0.0, 10.0]))
    p.update(d, det(0.5))
    for _ in range(int(CFG.verify_station_s / 0.1) + 5):   # lejos del punto: viajando
        p.update(d, det(0.5))
    assert d.mode == "VERIFY"                         # no se descarta por el traslado
    d.pos = verify_point(d, CFG)                      # ya está en posición
    for _ in range(int(CFG.verify_station_s / 0.1) + 2):
        p.update(d, det(0.5))
        if d.mode == "SEARCH":                        # descartado: el runner filtraría lo que sigue
            break
    assert d.mode == "SEARCH"


def test_policy_reports_events():
    from verification import CONFIRMED, DISCARDED
    p = T(VerificationPolicy(CFG))
    d = DroneState(id=0)
    assert p.update(d, det(0.9)) is None          # primera confirmación: todavía no
    assert p.update(d, det(0.9)) == CONFIRMED
    d2 = DroneState(id=1)
    p.update(d2, det(0.5))
    events = [p.update(d2, None) for _ in range(int(CFG.verify_total_s / 0.1) + 2)]
    assert DISCARDED in events



def test_verify_limits_are_in_seconds_not_in_camera_frames():
    """Mismo tiempo de espera con una cámara a 10 fps y a 2 fps (antes a 2 fps tardaba 5 veces más)."""
    from goals import verify_point
    import numpy as np
    for dt in (0.1, 0.5):
        p = T(VerificationPolicy(CFG), dt=dt)
        d = DroneState(id=0, target_pos=np.array([10.0, 0.0, 10.0]))
        p.update(d, det(0.5))
        started = p.now
        d.pos = verify_point(d, CFG)
        while d.mode == "VERIFY":
            p.update(d, det(0.5))
        assert 0 < p.now - started - CFG.verify_station_s <= dt + 1e-9, (dt, p.now - started)
