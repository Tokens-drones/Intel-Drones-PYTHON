import numpy as np
from control_config import ControlConfig
from state import DroneState
from rejected import RejectedZones
from messages import Message, MessageBus, TARGET_CONFIRMED, TARGET_REJECTED
from convergence import apply_message
from test_scenarios import run_model, TARGET

CFG = ControlConfig()
POS = np.array([20.0, 0.0, 20.0])


def test_message_arrives_one_tick_later_and_not_to_sender():
    bus = MessageBus()
    bus.broadcast(Message(TARGET_CONFIRMED, 0, POS))
    assert bus.collect(1) == []                      # todavía no se entrega
    bus.deliver([0, 1, 2])
    assert len(bus.collect(1)) == 1
    assert len(bus.collect(2)) == 1
    assert bus.collect(0) == []                      # el emisor no se lo manda a sí mismo


def test_confirmed_message_sends_searching_drone_to_converge():
    s, z = DroneState(id=1), RejectedZones(8.0)
    apply_message(s, z, Message(TARGET_CONFIRMED, 0, POS))
    assert s.mode == "CONVERGE" and np.allclose(s.target_pos, POS)


def test_confirmed_message_is_ignored_in_manual_mode():
    s, z = DroneState(id=1, mode="MANUAL"), RejectedZones(8.0)
    apply_message(s, z, Message(TARGET_CONFIRMED, 0, POS))
    assert s.mode == "MANUAL" and s.target_pos is None


def test_rejected_message_updates_local_memory():
    s, z = DroneState(id=1), RejectedZones(8.0)
    apply_message(s, z, Message(TARGET_REJECTED, 0, POS))
    assert z.contains(POS + 3.0)
    assert s.mode == "SEARCH"


def test_rejected_message_makes_a_verifying_drone_give_up_the_same_target():
    s, z = DroneState(id=1, mode="VERIFY", target_pos=POS + 2.0), RejectedZones(8.0)
    apply_message(s, z, Message(TARGET_REJECTED, 0, POS))
    assert s.mode == "SEARCH" and s.target_pos is None


def test_rejected_message_does_not_affect_a_drone_verifying_elsewhere():
    s, z = DroneState(id=1, mode="VERIFY", target_pos=POS + 50.0), RejectedZones(8.0)
    apply_message(s, z, Message(TARGET_REJECTED, 0, POS))
    assert s.mode == "VERIFY"


def test_drone_that_never_saw_the_target_still_converges_through_a_message():
    m = run_model(0.95)
    drone0_modes = [row[0] for row in m.mode_history]
    assert "VERIFY" not in drone0_modes              # nunca lo vio por sí mismo
    assert drone0_modes[-1] == "CONVERGE"            # llegó por el mensaje
    assert any(msg.kind == TARGET_CONFIRMED for msg in m.bus.log)


def test_every_agent_learns_a_rejected_place_from_messages():
    m = run_model(0.5)
    assert any(msg.kind == TARGET_REJECTED for msg in m.bus.log)
    assert all(a.zones.contains(np.array(TARGET)) for a in m.agents)