import numpy as np
from control_config import ControlConfig
from swarm_model import SwarmModel
from goals import converge_slot

CFG = ControlConfig()
SAFE_DIST = 1.5
TARGET = [45.0, 0.0, 30.0]


def run_model(max_conf, steps=3000, manual_ids=(), model_cls=SwarmModel):
    params = {"n_drones": 3, "width": 90, "depth": 60,
              "targets": [{"pos": TARGET, "max_conf": max_conf}],
              "manual_ids": list(manual_ids)}
    model = model_cls(params)
    model.run(steps=steps, display=False)
    return model


def min_distance(model):
    hist = np.array(model.history)
    n = hist.shape[1]
    return min(np.linalg.norm(hist[:, i] - hist[:, j], axis=1).min()
               for i in range(n) for j in range(i + 1, n))


def test_real_target_makes_all_drones_converge():
    m = run_model(0.95)
    states = [a.state for a in m.agents]
    assert all(s.mode == "CONVERGE" for s in states)
    for s in states:
        assert np.linalg.norm(s.pos - converge_slot(s, 3, CFG)) < 2.0
    assert min_distance(m) > SAFE_DIST


def test_decoy_is_discarded_and_nobody_converges():
    m = run_model(0.5)
    seen = {mode for row in m.mode_history for mode in row}
    assert "VERIFY" in seen
    assert "CONVERGE" not in seen
    assert min_distance(m) > SAFE_DIST


def test_manual_drone_is_never_commanded_but_others_converge():
    m = run_model(0.95, manual_ids=(1,))
    states = [a.state for a in m.agents]
    assert states[1].mode == "MANUAL"
    assert np.allclose(m.history[-1][1], m.history[0][1])      # no se movió
    assert states[0].mode == "CONVERGE" and states[2].mode == "CONVERGE"


def test_decoy_does_not_trap_a_drone_repeatedly():
    m = run_model(0.5, steps=6000)                             # 10 minutos simulados
    entries = {i: 0 for i in range(3)}
    for prev, cur in zip(m.mode_history, m.mode_history[1:]):
        for i in range(3):
            if prev[i] != "VERIFY" and cur[i] == "VERIFY":
                entries[i] += 1
    assert all(n <= 1 for n in entries.values()), entries