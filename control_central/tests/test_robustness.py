import numpy as np
from control_config import ControlConfig
from state import DroneState
from coverage import plan_coverage
from separation import separation_vector
from goals import converge_slot
from controller import SwarmController

CFG = ControlConfig()


def test_drones_in_same_position_get_separated_in_opposite_directions():
    a = DroneState(id=0, pos=np.zeros(3))
    b = DroneState(id=1, pos=np.zeros(3))
    va = separation_vector(a, [b], CFG.sep_radius)
    vb = separation_vector(b, [a], CFG.sep_radius)
    assert np.linalg.norm(va) > 0
    assert np.allclose(va, -vb)


def test_neighbor_sectors_do_not_share_lanes():
    plans = plan_coverage(3, 90, 60, CFG)
    xs = [{round(float(w[0]), 3) for w in p} for p in plans]
    assert not (xs[0] & xs[1]) and not (xs[1] & xs[2])


def test_converge_slots_keep_min_distance_with_many_drones():
    for n in (3, 4, 6, 8):
        target = np.array([0.0, 0.0, 0.0])
        slots = [converge_slot(DroneState(id=i, target_pos=target), n, CFG) for i in range(n)]
        for i in range(n):
            j = (i + 1) % n
            assert np.linalg.norm(slots[i] - slots[j]) >= CFG.sep_radius - 1e-6


def test_drone_slows_down_near_verify_point():
    c = SwarmController(CFG)
    d = DroneState(id=0, mode="VERIFY", pos=np.zeros(3), target_pos=np.array([0.0, -3.0, 0.0]))
    v = c.command(d, [])       # punto de verificación a 2 m: dentro de slow_radius
    assert np.linalg.norm(v) < CFG.speed


def test_missing_3d_position_does_not_crash():
    from detections import Detection
    from swarm_model import SwarmModel

    class NoPosVision:
        def observe(self, drone):
            return Detection("person", 0.9, (0, 0, 1, 1)), None

    class NoPosModel(SwarmModel):
        def build_vision(self):
            return NoPosVision()

    model = NoPosModel({"n_drones": 3, "width": 90, "depth": 60})
    model.run(steps=50, display=False)      # no debe lanzar excepción