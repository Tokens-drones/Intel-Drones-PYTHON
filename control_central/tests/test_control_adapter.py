import numpy as np
import pytest

from control_adapter import ControlAdapter
from goals import converge_slot
from control_config import ControlConfig
from world_sim import WorldSim

CFG = ControlConfig()
IDS = [10, 11, 12]                                       # ids de Unity NO contiguos, a propósito
STARTS = [(2.5, 10, 0), (32.5, 14, 0), (62.5, 18, 0)]
TARGET = np.array([45.0, 0.0, 30.0])


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def run_loop(steps, target=TARGET, max_conf=0.95, noise_px=0.0, on_step=None, drop_state_between=None):
    clock = Clock()
    adapter = ControlAdapter(width=90, depth=60, clock=clock)
    world = WorldSim(IDS, STARTS, target=target, max_conf=max_conf, noise_px=noise_px)
    history = {"modes": [], "min_dist": np.inf}
    for k in range(steps):
        if on_step:
            on_step(k, world, adapter)
        if not (drop_state_between and drop_state_between[0] <= k < drop_state_between[1]):
            adapter.on_state(world.state_msg())
        for m in world.detection_msgs():
            adapter.on_detections(m)
        world.apply(adapter.tick(), k)
        world.step()
        clock.t += world.dt
        history["modes"].append(adapter.modes())
        pos = [d["pos"] for d in world.drones.values()]
        history["min_dist"] = min(history["min_dist"], min(np.linalg.norm(pos[i] - pos[j])
                                  for i in range(3) for j in range(i + 1, 3)))
    return adapter, world, history


def test_real_target_all_drones_converge_and_commands_use_unity_ids():
    adapter, world, h = run_loop(1500, noise_px=2.0)
    assert set(adapter.modes().values()) == {"CONVERGE"}
    assert {uid for _, uid in world.commanded} == set(IDS)            # nunca 0, 1, 2
    states = [a.state for a in adapter.model.agents]
    assert np.linalg.norm(states[0].target_pos - TARGET) < 0.5        # ubicó al objetivo con ruido de píxeles
    for i, uid in enumerate(IDS):
        slot = converge_slot(states[i], 3, CFG)
        assert np.linalg.norm(world.drones[uid]["pos"] - slot) < 2.0
    assert h["min_dist"] > 1.5


def test_decoy_is_discarded_and_everyone_learns_it():
    adapter, _, h = run_loop(2500, max_conf=0.5)
    assert all(m != "CONVERGE" for modes in h["modes"] for m in modes.values())
    assert any("VERIFY" in modes.values() for modes in h["modes"])
    assert all(a.zones.contains(TARGET) for a in adapter.model.agents)   # por mensajes entre agentes


def test_no_target_means_a_normal_search_without_errors():
    adapter, world, h = run_loop(600, target=None)
    assert set(adapter.modes().values()) == {"SEARCH"}
    assert all(d["pos"][1] > 5 for d in world.drones.values())


def test_manual_drone_gets_no_commands_and_rejoins_the_convergence():
    def toggle(k, world, adapter):
        if k == 20:
            world.drones[11]["mode"] = "manual"
        if k == 700:
            world.drones[11]["mode"] = "auto"

    adapter, world, h = run_loop(1500, on_step=toggle)
    assert not [1 for step, uid in world.commanded if uid == 11 and 20 <= step < 700]
    assert [1 for step, uid in world.commanded if uid == 11 and step >= 700]
    assert set(adapter.modes().values()) == {"CONVERGE"}              # el objetivo se confirmó mientras estaba en manual


def test_manual_drone_resumes_its_search_when_there_is_no_target():
    def toggle(k, world, adapter):
        world.drones[10]["mode"] = "manual" if 30 <= k < 60 else "auto"

    adapter, _, h = run_loop(100, target=None, on_step=toggle)
    assert h["modes"][45][10] == "MANUAL"
    assert h["modes"][-1][10] == "SEARCH"


def test_state_watchdog_stops_drones_once_then_stays_quiet_then_resumes():
    clock = Clock()
    adapter = ControlAdapter(clock=clock)
    world = WorldSim(IDS, STARTS)
    adapter.on_state(world.state_msg())
    assert adapter.tick() is not None                                  # funciona normal
    clock.t += 1.5                                                     # Unity se calló
    hold = adapter.tick()
    assert hold and all(c["velocity"] == [0.0, 0.0, 0.0] for c in hold)
    assert {c["id"] for c in hold} == set(IDS)
    assert adapter.tick() is None                                      # no repite
    adapter.on_state(world.state_msg())                                # Unity vuelve
    resumed = adapter.tick()
    assert resumed and any(any(v != 0 for v in c["velocity"]) for c in resumed)


def test_commands_are_plain_json_types():
    adapter = ControlAdapter(clock=Clock())
    adapter.on_state(WorldSim(IDS, STARTS).state_msg())
    cmds = adapter.tick()
    import json
    json.dumps(cmds, allow_nan=False)                                  # sin tipos de numpy


def test_unknown_drone_and_messages_before_the_first_state_are_ignored():
    adapter = ControlAdapter(clock=Clock())
    adapter.on_detections({"drone_id": 10, "detections": []})          # aún no hay modelo
    assert adapter.tick() is None
    world = WorldSim(IDS, STARTS)
    adapter.on_state(world.state_msg())
    adapter.on_detections({"drone_id": 99, "detections": [], "frame_id": 1})
    msg = world.state_msg()
    msg["drones"].append({"id": 99, "pos": [0, 0, 0]})
    adapter.on_state(msg)                                              # dron nuevo: se ignora sin tronar
    assert set(adapter.modes()) == set(IDS)


def test_detections_without_pose_cannot_confirm_a_target():
    clock = Clock()
    adapter = ControlAdapter(width=90, depth=60, clock=clock)
    world = WorldSim(IDS, STARTS, target=TARGET)
    for k in range(400):
        adapter.on_state(world.state_msg())
        for m in world.detection_msgs():
            m.pop("frame")                                             # llegan tarde: sin pose
            adapter.on_detections(m)
        world.apply(adapter.tick(), k)
        world.step()
        clock.t += world.dt
    assert "CONVERGE" not in adapter.modes().values()
    assert adapter.vision.dropped_no_pose > 0


def _run_until_vision_dies_in_verify(stale_ticks, steps_after=700):
    """Corre con un señuelo; en cuanto un dron entra a VERIFY la visión deja de responder."""
    clock = Clock()
    adapter = ControlAdapter(width=90, depth=60, clock=clock)
    world = WorldSim(IDS, STARTS, target=TARGET, max_conf=0.5)
    if stale_ticks is not None:
        from control_config import ControlConfig
        adapter.on_state(world.state_msg())                           # crea el modelo
        adapter.model.cfg = ControlConfig(vision_stale_ticks=stale_ticks)
    vision_alive, verify_started, modes_late = True, None, []
    for k in range(2500):
        adapter.on_state(world.state_msg())
        if vision_alive:
            for m in world.detection_msgs():
                adapter.on_detections(m)
        world.apply(adapter.tick(), k)
        world.step()
        clock.t += world.dt
        in_verify = "VERIFY" in adapter.modes().values()
        if vision_alive and in_verify:
            vision_alive, verify_started = False, k                   # visión muda justo ahora
        if verify_started is not None and k > verify_started + steps_after:
            modes_late.append(in_verify)
    return verify_started, modes_late


def test_a_silent_vision_node_does_not_leave_a_drone_in_verify_forever():
    started, late = _run_until_vision_dies_in_verify(stale_ticks=None)
    assert started is not None, "la prueba nunca llegó a VERIFY"
    assert late and not any(late)                                     # volvió a SEARCH


def test_control_experiment_without_the_stale_mechanism_the_drone_stays_stuck():
    started, late = _run_until_vision_dies_in_verify(stale_ticks=10**9)
    assert started is not None and late and all(late)                 # sin el mecanismo, atorado


def test_origin_shifts_the_search_area():
    adapter = ControlAdapter(width=30, depth=30, origin=(100.0, 200.0), clock=Clock())
    adapter.on_state(WorldSim(IDS, STARTS).state_msg())
    wps = np.array([w for a in adapter.model.agents for w in a.state.waypoints])
    assert wps[:, 0].min() >= 100 and wps[:, 0].max() <= 130
    assert wps[:, 2].min() >= 200 and wps[:, 2].max() <= 230