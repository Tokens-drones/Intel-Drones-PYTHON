import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
from config import ControlConfig
from state import DroneState
from coverage import plan_coverage
from fake_vision import FakeVision, FakeTarget
from swarm_runner import SwarmRunner
from goals import converge_slot

CFG = ControlConfig()
SAFE_DIST = 1.5
TARGET = np.array([45.0, 0.0, 30.0])


def make_swarm(manual_ids=()):
    plans = plan_coverage(3, 90, 60, CFG)
    states = []
    for i in range(3):
        start = plans[i][0].copy(); start[2] = 0.0
        states.append(DroneState(id=i, pos=start, waypoints=plans[i],
                                 mode="MANUAL" if i in manual_ids else "SEARCH"))
    return states


def run(states, vision, steps):
    runner = SwarmRunner(CFG, vision)
    min_dist, seen = float("inf"), set()
    for _ in range(steps):
        runner.tick(states)
        for s in states:
            seen.add(s.mode)
        for i in range(len(states)):
            for j in range(i + 1, len(states)):
                min_dist = min(min_dist, np.linalg.norm(states[i].pos - states[j].pos))
    return min_dist, seen


def test_real_target_makes_all_drones_converge():
    states = make_swarm()
    min_dist, _ = run(states, FakeVision([FakeTarget(TARGET, 0.95)]), 3000)
    assert all(s.mode == "CONVERGE" for s in states)
    for s in states:
        slot = converge_slot(s, 3, CFG)
        assert np.linalg.norm(s.pos - slot) < 2.0
    assert min_dist > SAFE_DIST


def test_decoy_is_discarded_and_nobody_converges():
    states = make_swarm()
    min_dist, seen = run(states, FakeVision([FakeTarget(TARGET, 0.5)]), 3000)
    assert "VERIFY" in seen
    assert "CONVERGE" not in seen
    assert min_dist > SAFE_DIST


def test_manual_drone_is_never_commanded_but_others_converge():
    states = make_swarm(manual_ids=(1,))
    start = states[1].pos.copy()
    run(states, FakeVision([FakeTarget(TARGET, 0.95)]), 3000)
    assert states[1].mode == "MANUAL"
    assert np.allclose(states[1].pos, start)
    assert states[0].mode == "CONVERGE" and states[2].mode == "CONVERGE"