import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pytest
from config import ControlConfig
from state import DroneState
from controller import SwarmController
from sim_physics import integrate

SAFE_DIST = 1.5   # m, distancia de choque + margen. Ajusta al tamaño del dron en Unity.


def run_crossing(z_offset, steps=800):
    """Dos drones a la misma altura volando de frente."""
    cfg = ControlConfig()
    ctrl = SwarmController(cfg)
    a = DroneState(id=0, pos=np.array([0.0, 10.0, 0.0]),
                   waypoints=[np.array([40.0, 10.0, 0.0])])
    b = DroneState(id=1, pos=np.array([40.0, 10.0, z_offset]),
                   waypoints=[np.array([0.0, 10.0, z_offset])])
    states = [a, b]
    min_dist = float("inf")
    for _ in range(steps):
        for s in states:
            others = [o for o in states if o is not s]
            cmd = ctrl.command(s, others)
            if cmd is not None:
                s.vel = cmd
        integrate(states, cfg.dt)
        min_dist = min(min_dist, np.linalg.norm(a.pos - b.pos))
    return a, b, min_dist


@pytest.mark.parametrize("z_offset", [0.0, 0.5, 2.0])
def test_crossing_drones_do_not_collide_and_reach_goal(z_offset):
    a, b, min_dist = run_crossing(z_offset)
    assert min_dist > SAFE_DIST, f"se acercaron a {min_dist:.2f} m"
    assert a.wp_i == 1 and b.wp_i == 1, "algún dron no llegó a su meta (deadlock)"