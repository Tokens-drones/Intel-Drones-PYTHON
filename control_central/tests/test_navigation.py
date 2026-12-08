import numpy as np

from control_adapter import ControlAdapter
from control_config import ControlConfig
from controller import SwarmController
from navigator import Navigator
from obstacles import Box, boxes_from_dicts
from sim_physics import integrate
from state import DroneState
from swarm_model import SwarmModel
from world_sim import WorldSim

CFG = ControlConfig()
WALL = [Box.from_center_size((45, 15, 30), (4, 30, 40))]          # x 43-47, y 0-30, z 10-50
BUILDINGS = [{"center": [22, 15, 30], "size": [10, 30, 30]},      # cruza los carriles del dron 0
             {"center": [39, 15, 30], "size": [2, 30, 20]}]       # pared entre el dron 1 y el objetivo
TARGET = [45.0, 0.0, 30.0]


def inside_any(p, boxes):
    return any(b.contains(p) for b in boxes)


def clearance(p, boxes):
    return min(float(np.linalg.norm(np.maximum(np.maximum(np.array(b.lo) - p, p - np.array(b.hi)), 0.0)))
               for b in boxes)


def fly(controller, drone, steps, done=lambda d: False):
    """Simula un dron solo. Devuelve (posiciones, pasos usados)."""
    trail = []
    for k in range(steps):
        cmd = controller.command(drone, [])
        drone.vel = cmd if cmd is not None else np.zeros(3)
        integrate([drone], CFG.dt)
        trail.append(drone.pos.copy())
        if done(drone):
            return trail, k + 1
    return trail, steps


# ------------------------------------------------------------------ un dron

def test_a_drone_flies_around_the_wall_and_reaches_its_waypoint():
    nav = Navigator(CFG, WALL)
    drone = DroneState(id=0, pos=np.array([20.0, 12.0, 30.0]), waypoints=[np.array([70.0, 12.0, 30.0])])
    trail, steps = fly(SwarmController(CFG, nav), drone, 1500, done=lambda d: d.wp_i == 1)
    assert drone.wp_i == 1, "no llegó a su waypoint"
    assert not any(inside_any(p, WALL) for p in trail)
    assert min(clearance(p, WALL) for p in trail) > 1.5
    assert nav.plans == 1                                            # planeó una vez y siguió la ruta
    straight_steps = 50.0 / (CFG.speed * CFG.dt)
    assert steps < straight_steps * 1.6                              # el rodeo no es exagerado


def test_control_experiment_without_a_navigator_the_drone_crosses_the_wall():
    drone = DroneState(id=0, pos=np.array([20.0, 12.0, 30.0]), waypoints=[np.array([70.0, 12.0, 30.0])])
    trail, _ = fly(SwarmController(CFG), drone, 400, done=lambda d: d.wp_i == 1)
    assert any(inside_any(p, WALL) for p in trail)


def test_search_skips_a_waypoint_that_is_inside_an_obstacle():
    drone = DroneState(id=0, pos=np.array([20.0, 12.0, 30.0]),
                       waypoints=[np.array([45.0, 12.0, 30.0]),     # dentro de la pared
                                  np.array([70.0, 12.0, 30.0])])
    trail, _ = fly(SwarmController(CFG, Navigator(CFG, WALL)), drone, 1500, done=lambda d: d.wp_i == 2)
    assert drone.wp_i == 2 and np.linalg.norm(drone.pos - [70, 12, 30]) < 1.5
    assert not any(inside_any(p, WALL) for p in trail)


def test_verify_point_inside_an_obstacle_ends_in_a_hover_at_the_nearest_free_point():
    # verify_point = objetivo + (0, 5 + id, 0) = (45, 12, 30): dentro de la pared
    drone = DroneState(id=0, mode="VERIFY", pos=np.array([20.0, 12.0, 30.0]),
                       target_pos=np.array([45.0, 7.0, 30.0]))
    trail, _ = fly(SwarmController(CFG, Navigator(CFG, WALL)), drone, 1200)
    assert not any(inside_any(p, WALL) for p in trail)
    assert np.linalg.norm(drone.vel) < 0.5                           # terminó quieto, no empujando la pared
    assert np.linalg.norm(drone.pos - [45, 12, 30]) < 12


def test_navigator_without_obstacles_gives_the_same_commands_as_no_navigator():
    rng = np.random.default_rng(5)
    for mode in ("SEARCH", "VERIFY", "CONVERGE"):
        for _ in range(10):
            pos = rng.uniform(0, 60, 3) + [0, 5, 0]
            make = lambda: DroneState(id=1, mode=mode, pos=pos.copy(), target_pos=np.array([45.0, 0.0, 30.0]),
                                      waypoints=[np.array([80.0, 12.0, 50.0])])
            plain = SwarmController(CFG).command(make(), [])
            with_nav = SwarmController(CFG, Navigator(CFG, [])).command(make(), [])
            assert np.allclose(plain, with_nav)


# ------------------------------------------------------------------ el navegador

def test_small_goal_drift_corrects_the_last_point_without_replanning_but_a_big_move_replans():
    nav = Navigator(CFG, WALL)
    drone = DroneState(id=0, mode="VERIFY", pos=np.array([20.0, 12.0, 30.0]))
    nav.next_point(drone, np.array([70.0, 12.0, 30.0]))
    nav.next_point(drone, np.array([70.5, 12.0, 30.0]))              # la estimación del objetivo se movió medio metro
    assert nav.plans == 1
    point, is_last = nav.next_point(drone, np.array([70.5, 12.0, 30.0]))
    assert nav._routes[0].points[-1][0] == 70.5
    nav.next_point(drone, np.array([70.0, 12.0, 50.0]))              # se movió 20 m
    assert nav.plans == 2


def test_an_unreachable_goal_is_planned_once_not_every_tick():
    room = boxes_from_dicts([{"center": c, "size": s} for c, s in [
        ((60, 15, 30), (1, 40, 42)), ((90, 15, 30), (1, 40, 42)),
        ((75, 15, 10), (31, 40, 1)), ((75, 15, 50), (31, 40, 1)), ((75, 35, 30), (31, 1, 42))]])
    nav = Navigator(CFG, room)
    drone = DroneState(id=0, mode="VERIFY", pos=np.array([20.0, 12.0, 30.0]))
    for _ in range(50):
        assert nav.next_point(drone, np.array([75.0, 12.0, 30.0])) is None
    assert nav.plans == 1 and nav.unreachable == 1


def test_a_drone_pushed_off_its_route_triggers_a_replan():
    nav = Navigator(CFG, WALL)
    drone = DroneState(id=0, mode="VERIFY", pos=np.array([20.0, 12.0, 30.0]))
    nav.next_point(drone, np.array([70.0, 12.0, 30.0]))
    drone.pos = np.array([20.0, 12.0, 45.0])                         # lo sacaron 15 m de la ruta
    nav.next_point(drone, np.array([70.0, 12.0, 30.0]))
    assert nav.plans == 2


# ------------------------------------------------------------------ el enjambre

def _run_swarm(obstacles, steps=4000):
    params = {"n_drones": 3, "width": 90, "depth": 60, "targets": [{"pos": TARGET, "max_conf": 0.95}]}
    if obstacles:
        params["obstacles"] = obstacles
    model = SwarmModel(params)
    model.run(steps=steps, display=False)
    return model, np.array(model.history).reshape(-1, 3)


def test_swarm_converges_around_buildings_without_entering_them():
    boxes = boxes_from_dicts(BUILDINGS)
    model, positions = _run_swarm(BUILDINGS)
    assert model.mode_history[-1] == ["CONVERGE"] * 3
    assert not any(inside_any(p, boxes) for p in positions)
    assert min(clearance(p, boxes) for p in positions) > 1.5
    assert model.navigator.plans < 40 and model.navigator.unreachable == 0


def test_control_experiment_swarm_unaware_of_the_buildings_flies_through_them():
    _, positions = _run_swarm(None)
    assert sum(inside_any(p, boxes_from_dicts(BUILDINGS)) for p in positions) > 0


def test_live_adapter_with_obstacles_converges_without_entering_them():
    class Clock:
        t = 0.0
        def __call__(self):
            return self.t

    clock = Clock()
    boxes = boxes_from_dicts(BUILDINGS)
    adapter = ControlAdapter(width=90, depth=60, clock=clock, obstacles=BUILDINGS)
    world = WorldSim([10, 11, 12], [(2.5, 10, 0), (32.5, 14, 0), (62.5, 18, 0)], target=np.array(TARGET))
    inside = 0
    for k in range(2500):
        adapter.on_state(world.state_msg())
        for m in world.detection_msgs():
            adapter.on_detections(m)
        world.apply(adapter.tick(), k)
        world.step()
        clock.t += world.dt
        inside += sum(inside_any(d["pos"], boxes) for d in world.drones.values())
    assert adapter.model.navigator is not None
    assert set(adapter.modes().values()) == {"CONVERGE"}
    assert inside == 0


# ---------------------------------------------------------------- revisión del PR: separación y margen

def _cross_next_to_wall(controller, steps=900):
    """Dos drones se cruzan de frente pegados a la pared. Devuelve la holgura mínima a la pared."""
    a = DroneState(id=0, pos=np.array([40.4, 12.0, 8.0]), waypoints=[np.array([40.4, 12.0, 52.0])])
    b = DroneState(id=1, pos=np.array([40.4, 12.0, 52.0]), waypoints=[np.array([40.4, 12.0, 8.0])])
    worst = np.inf
    for _ in range(steps):
        for s in (a, b):
            cmd = controller.command(s, [o for o in (a, b) if o is not s])
            s.vel = cmd if cmd is not None else np.zeros(3)
        integrate([a, b], CFG.dt)
        worst = min(worst, clearance(a.pos, WALL), clearance(b.pos, WALL))
    return worst


def test_separation_does_not_push_a_drone_into_the_safety_margin():
    worst = _cross_next_to_wall(SwarmController(CFG, Navigator(CFG, WALL)))
    assert worst >= CFG.nav_margin - 0.2


def test_control_experiment_without_the_obstacle_filter_separation_does_enter_the_margin():
    nav = Navigator(CFG, WALL)
    nav.keep_clear = lambda pos, v, band=0.5: v                      # se apaga el mecanismo
    assert _cross_next_to_wall(SwarmController(CFG, nav)) < CFG.nav_margin - 1.0


def test_a_drone_inside_the_margin_plans_a_way_out_instead_of_skipping_waypoints():
    gap = [Box.from_center_size((41, 15, 30), (2, 30, 40)), Box.from_center_size((47, 15, 30), (2, 30, 40))]
    nav = Navigator(CFG, gap)
    ctrl = SwarmController(CFG, nav)
    wps = [np.array([44.0, 12.0, 5.0]), np.array([20.0, 12.0, 5.0]), np.array([10.0, 12.0, 5.0])]
    d = DroneState(id=0, pos=np.array([44.0, 12.0, 30.0]), waypoints=wps)    # dentro del margen de ambos
    for _ in range(30):
        cmd = ctrl.command(d, [])
        d.vel = cmd if cmd is not None else np.zeros(3)
        integrate([d], CFG.dt)
    assert nav.unreachable == 0 and d.wp_i == 0                      # no saltó ningún waypoint
    assert np.linalg.norm(d.vel) > 0.5                               # se está moviendo para salir
