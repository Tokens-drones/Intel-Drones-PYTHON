import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
from config import ControlConfig
from state import DroneState
from controller import SwarmController
from separation import separation_vector


def test_manual_mode_returns_none():
    c = SwarmController(ControlConfig())
    d = DroneState(id=0, mode="MANUAL", waypoints=[np.array([10.0, 10.0, 0.0])])
    assert c.command(d, []) is None


def test_finished_sector_stops():
    c = SwarmController(ControlConfig())
    d = DroneState(id=0)
    assert np.allclose(c.command(d, []), np.zeros(3))


def test_speed_never_exceeds_max():
    cfg = ControlConfig()
    c = SwarmController(cfg)
    d = DroneState(id=0, waypoints=[np.array([100.0, 0.0, 0.0])])
    v = c.command(d, [])
    assert np.linalg.norm(v) <= cfg.speed + 1e-9


def test_separation_pushes_apart():
    a = DroneState(id=0, pos=np.array([0.0, 0.0, 0.0]))
    b = DroneState(id=1, pos=np.array([1.0, 0.0, 0.0]))
    v = separation_vector(a, [b], radius=6.0)
    assert v[0] < 0   # a se aleja de b hacia -x