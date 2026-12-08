"""Los waypoints de SEARCH que se saltan por inalcanzables ya no pasan en silencio."""
import logging

import numpy as np

from control_adapter import ControlAdapter
from control_config import ControlConfig
from controller import SwarmController
from coverage_report import coverage_gaps, format_gaps
from navigator import Navigator
from obstacles import Box
from sim_physics import integrate
from state import DroneState
from world_sim import WorldSim

CFG = ControlConfig()
WALL = [Box.from_center_size((45, 15, 30), (4, 30, 40))]          # x 43-47
BUILDINGS = [{"center": [12.5, 15, 58], "size": [4, 30, 4]}]       # tapa un extremo de carril del dron 0


def fly_search(waypoints, boxes, steps=1500):
    drone = DroneState(id=7, pos=np.array([20.0, 12.0, 30.0]), waypoints=waypoints)
    ctrl = SwarmController(CFG, Navigator(CFG, boxes) if boxes else None)
    for _ in range(steps):
        cmd = ctrl.command(drone, [])
        drone.vel = cmd if cmd is not None else np.zeros(3)
        integrate([drone], CFG.dt)
        if drone.wp_i >= len(waypoints):
            break
    return drone


def test_a_skipped_waypoint_is_recorded_and_logged(caplog):
    wps = [np.array([45.0, 12.0, 30.0]), np.array([70.0, 12.0, 30.0])]     # el primero, dentro de la pared
    with caplog.at_level(logging.WARNING, logger="control.coverage"):
        drone = fly_search(wps, WALL)
    assert drone.skipped == [0]
    assert len([r for r in caplog.records if "inalcanzable" in r.message]) == 1      # una vez, no cada tick
    assert "dron 7" in caplog.text and "sin cubrir" in caplog.text


def test_control_experiment_without_obstacles_nothing_is_skipped(caplog):
    wps = [np.array([45.0, 12.0, 30.0]), np.array([70.0, 12.0, 30.0])]
    with caplog.at_level(logging.WARNING, logger="control.coverage"):
        drone = fly_search(wps, [])
    assert drone.skipped == []
    assert not caplog.records


def test_the_report_counts_and_locates_the_skipped_waypoints():
    wps = [np.array([45.0, 12.0, 30.0]), np.array([70.0, 12.0, 30.0]), np.array([46.0, 12.0, 20.0])]
    drone = fly_search(wps, WALL)
    gaps = coverage_gaps([drone, DroneState(id=8, waypoints=[np.zeros(3)])])       # el dron 8 no saltó nada
    assert list(gaps) == [7]
    assert gaps[7]["skipped"] == 2 and gaps[7]["total"] == 3
    assert abs(gaps[7]["fraction"] - 2 / 3) < 1e-9
    assert gaps[7]["points"] == [(45.0, 12.0, 30.0), (46.0, 12.0, 20.0)]
    assert "2 de 3" in format_gaps(gaps)
    assert "cobertura completa" in format_gaps({})


def test_the_adapter_reports_the_gaps_by_unity_id():
    ids, starts = [10, 11, 12], [(2.5, 10, 0), (32.5, 14, 0), (62.5, 18, 0)]
    world = WorldSim(ids, starts, target=np.array([500.0, 0.0, 500.0]))         # objetivo inalcanzable: todos buscan
    clock = type("C", (), {"t": 0.0, "__call__": lambda self: self.t})()
    adapter = ControlAdapter(width=90, depth=60, clock=clock, obstacles=BUILDINGS)
    assert adapter.coverage_gaps() == {}                                        # antes del primer state
    for k in range(3000):
        adapter.on_state(world.state_msg())
        world.apply(adapter.tick(), k)
        world.step()
        clock.t += world.dt
    gaps = adapter.coverage_gaps()
    assert set(gaps) <= set(ids)
    assert set(gaps) == {10} and gaps[10]["skipped"] >= 1                              # el edificio tapa un waypoint del dron 0
