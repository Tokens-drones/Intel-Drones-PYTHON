"""Pruebas de los problemas encontrados en la revisión (cada una falla sin su arreglo)."""
import asyncio

import pytest

import protocol as P
from client import HubError
from tests.helpers import connect, running_hub


def run(coro):
    return asyncio.run(asyncio.wait_for(coro, 10))


@pytest.mark.parametrize("raw", [
    '{"type": "command", "drones": [{"id": 0, "velocity": [1e999, 0, 0]}]}',
    '{"type": "state", "t": 0, "drones": [{"id": 0, "pos": [-1e999, 0, 0]}]}',
])
def test_overflowing_floats_are_rejected_by_validation(raw):
    with pytest.raises(P.ProtocolError):
        P.decode_json(raw)


@pytest.mark.parametrize("det", [
    {"confidence": 7.5, "bounding_box": [0, 0, 1, 1]},
    {"confidence": -0.1, "bounding_box": [0, 0, 1, 1]},
    {"confidence": 0.9, "bounding_box": [50, 50, 10, 10]},
])
def test_out_of_range_detections_are_rejected(det):
    with pytest.raises(P.ProtocolError):
        P.validate(P.detections(0, 0, [det]))


def test_vel_must_be_a_vector_when_present():
    with pytest.raises(P.ProtocolError):
        P.validate(P.state(0, [{"id": 0, "pos": [0, 0, 0], "vel": "rápido"}]))
    P.validate(P.state(0, [{"id": 0, "pos": [0, 0, 0]}]))       # sin vel sigue siendo válido


def test_second_control_is_rejected_and_first_keeps_working():
    async def scenario():
        async with running_hub() as (_, url):
            first = await connect("control", url, "control-A")
            unity = await connect("unity", url)
            with pytest.raises(HubError):
                await connect("control", url, "control-B")
            await first.send(P.command([{"id": 0, "velocity": [1, 0, 0]}]))
            assert (await unity.recv(timeout=2))["type"] == "command"
    run(scenario())


def test_a_control_can_reconnect_after_the_first_one_leaves():
    async def scenario():
        async with running_hub() as (_, url):
            first = await connect("control", url)
            await first.close()
            await asyncio.sleep(0.2)
            second = await connect("control", url)       # no debe quedar bloqueado
            assert second.client_id != first.client_id
    run(scenario())
