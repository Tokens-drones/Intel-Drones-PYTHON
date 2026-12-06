
from control_config import ControlConfig
from state import DroneState
from detections import Detection, best_detection
from verification import VerificationPolicy

CFG = ControlConfig()


def det(conf):
    return Detection("person", conf, (0, 0, 10, 10))


def test_high_confidence_needs_two_frames_to_converge():
    p, d = VerificationPolicy(CFG), DroneState(id=0)
    p.update(d, det(0.9))
    assert d.mode == "VERIFY"
    p.update(d, det(0.9))
    assert d.mode == "CONVERGE"


def test_low_confidence_enters_verify():
    p, d = VerificationPolicy(CFG), DroneState(id=0)
    p.update(d, det(0.5))
    assert d.mode == "VERIFY"


def test_below_floor_is_ignored():
    p, d = VerificationPolicy(CFG), DroneState(id=0)
    p.update(d, det(0.2))
    assert d.mode == "SEARCH"


def test_confirmations_must_be_consecutive():
    p, d = VerificationPolicy(CFG), DroneState(id=0)
    p.update(d, det(0.9))
    p.update(d, det(0.5))
    assert d.confirm_count == 0
    p.update(d, det(0.9))
    assert d.mode == "VERIFY"   # reinició la cuenta


def test_verify_is_discarded_after_too_long():
    p, d = VerificationPolicy(CFG), DroneState(id=0)
    p.update(d, det(0.5))
    for _ in range(CFG.verify_total_frames + 1):
        p.update(d, None)
    assert d.mode == "SEARCH"


def test_manual_mode_is_never_changed():
    p, d = VerificationPolicy(CFG), DroneState(id=0, mode="MANUAL")
    p.update(d, det(0.95))
    assert d.mode == "MANUAL"


def test_best_detection_picks_highest_confidence():
    msg = {"detections": [
        {"confidence": 0.6, "bounding_box": [0, 0, 1, 1]},
        {"confidence": 0.9, "bounding_box": [2, 2, 3, 3]},
    ]}
    assert best_detection(msg).confidence == 0.9
    assert best_detection({"detections": []}) is None


def test_timeout_counts_only_frames_on_station():
    from goals import verify_point
    import numpy as np
    p = VerificationPolicy(CFG)
    d = DroneState(id=0, target_pos=np.array([10.0, 0.0, 10.0]))
    p.update(d, det(0.5))
    for _ in range(CFG.verify_station_frames + 5):   # lejos del punto: viajando
        p.update(d, det(0.5))
    assert d.mode == "VERIFY"                         # no se descarta por el traslado
    d.pos = verify_point(d, CFG)                      # ya está en posición
    for _ in range(CFG.verify_station_frames + 2):
        p.update(d, det(0.5))
        if d.mode == "SEARCH":                        # descartado: el runner filtraría lo que sigue
            break
    assert d.mode == "SEARCH"


def test_policy_reports_events():
    from verification import CONFIRMED, DISCARDED
    p = VerificationPolicy(CFG)
    d = DroneState(id=0)
    assert p.update(d, det(0.9)) is None          # primera confirmación: todavía no
    assert p.update(d, det(0.9)) == CONFIRMED
    d2 = DroneState(id=1)
    p.update(d2, det(0.5))
    events = [p.update(d2, None) for _ in range(CFG.verify_total_frames + 1)]
    assert DISCARDED in events