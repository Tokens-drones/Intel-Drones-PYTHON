"""Un waypoint de SEARCH inalcanzable ya no se pierde en silencio ni pierde el carril entero:
se acorta el carril hasta el obstáculo, y lo que queda sin cubrir se avisa y se cuenta."""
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
NO_REPAIR = ControlConfig(repair_lanes=False)
END_BLOCKED = [Box.from_center_size((2.5, 15, 58), (4, 30, 4))]          # tapa el extremo (2.5, 10, 60)
WHOLE_LANE = [Box.from_center_size((2.5, 15, 30), (4, 30, 80))]         # tapa el carril x=2.5 de punta a punta
BUILDINGS = [{"center": [12.5, 15, 58], "size": [4, 30, 4]}]            # tapa un extremo de carril del dron 0


def lanes():
    """Dos carriles contiguos de un zigzag (inicio y fin de cada uno, de dos en dos)."""
    return [np.array(p, dtype=float) for p in [(2.5, 10, 0), (2.5, 10, 60), (7.5, 10, 60), (7.5, 10, 0)]]


def fly_search(boxes, cfg=CFG, steps=2500):
    wps = lanes()
    drone = DroneState(id=7, pos=wps[0].copy(), waypoints=wps)
    ctrl = SwarmController(cfg, Navigator(cfg, boxes) if boxes else None)
    trail = []
    for _ in range(steps):
        cmd = ctrl.command(drone, [])
        drone.vel = cmd if cmd is not None else np.zeros(3)
        integrate([drone], cfg.dt)
        trail.append(drone.pos.copy())
        if drone.wp_i >= len(wps):
            break
    return drone, np.array(trail)


def lane_reach(trail):
    """Hasta qué z llegó el dron volando sobre el carril x = 2.5."""
    on_lane = trail[np.abs(trail[:, 0] - 2.5) < 1.5]
    return float(on_lane[:, 2].max())


def test_a_lane_blocked_at_its_end_is_shortened_not_lost(caplog):
    with caplog.at_level(logging.WARNING, logger="control.coverage"):
        drone, trail = fly_search(END_BLOCKED)
    assert drone.skipped == [] and len(drone.adjusted) == 1
    assert drone.adjusted[0][0] == 1 and drone.adjusted[0][1] > 0
    assert lane_reach(trail) > 48.0                     # cubrió casi todo el carril (el edificio empieza en z = 56)
    assert len([r for r in caplog.records if "inalcanzable" in r.message]) == 1      # un aviso, no uno por tick
    assert "dron 7" in caplog.text and "sin cubrir" in caplog.text


def test_control_experiment_without_repair_the_whole_lane_is_lost(caplog):
    with caplog.at_level(logging.WARNING, logger="control.coverage"):
        drone, trail = fly_search(END_BLOCKED, cfg=NO_REPAIR)
    assert drone.skipped == [1] and drone.adjusted == []
    assert lane_reach(trail) < 20.0                     # se fue en diagonal al carril siguiente


def test_a_lane_blocked_from_end_to_end_is_skipped_and_reported():
    drone, _ = fly_search(WHOLE_LANE)
    assert drone.skipped and drone.adjusted == []       # no queda ningún punto del carril al que llegar


def test_control_experiment_without_obstacles_nothing_is_adjusted_or_skipped(caplog):
    with caplog.at_level(logging.WARNING, logger="control.coverage"):
        drone, trail = fly_search([])
    assert drone.skipped == [] and drone.adjusted == []
    assert not caplog.records
    assert lane_reach(trail) > 59.0


def test_the_report_counts_both_kinds_of_gaps():
    shortened, _ = fly_search(END_BLOCKED)
    lost, _ = fly_search(WHOLE_LANE)
    lost.id = 8
    gaps = coverage_gaps([shortened, lost, DroneState(id=9, waypoints=[np.zeros(3)])])   # el 9 no tuvo problemas
    assert set(gaps) == {7, 8}
    assert gaps[7]["adjusted"] == 1 and gaps[7]["skipped"] == 0 and gaps[7]["uncovered_m"] > 0
    assert gaps[8]["skipped"] >= 1 and gaps[8]["points"]
    text = format_gaps(gaps)
    assert "carriles acortados: 1" in text and "waypoints saltados" in text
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
    assert set(gaps) == {10}                                                    # el edificio tapa un carril del dron 0
    assert gaps[10]["adjusted"] >= 1 and gaps[10]["uncovered_m"] > 0 and gaps[10]["skipped"] == 0
