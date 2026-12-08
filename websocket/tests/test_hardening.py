"""Robustez: versión del protocolo, tamaño máximo, reconexión del cliente y watchdog de Unity."""
import asyncio
import socket

import pytest
from websockets.asyncio.client import connect as raw_connect
from websockets.exceptions import ConnectionClosed

import protocol as P
from client import HubClient, HubError
from server import Hub, start
from sim.fake_unity import FakeUnity
from tests.helpers import connect, running_hub


def run(coro, timeout=15):
    return asyncio.run(asyncio.wait_for(coro, timeout))


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_hello_with_other_version_is_rejected():
    async def scenario():
        async with running_hub() as (_, url):
            ws = await raw_connect(url)
            await ws.send(P.encode_json({"type": "hello", "role": "unity", "version": 99}))
            reply = P.decode_json(await ws.recv())
            assert reply["type"] == "error" and "versión" in reply["reason"]
            with pytest.raises(ConnectionClosed):
                await ws.recv()
    run(scenario())


def test_hello_without_version_is_accepted():
    async def scenario():
        async with running_hub() as (_, url):
            ws = await raw_connect(url)
            await ws.send(P.encode_json({"type": "hello", "role": "monitor"}))
            assert P.decode_json(await ws.recv())["type"] == "welcome"
            await ws.close()
    run(scenario())


def test_message_over_the_size_limit_closes_only_that_client():
    async def scenario():
        async with running_hub() as (hub, url):
            big = await connect("unity", url)
            other = await connect("control", url)
            with pytest.raises(ConnectionClosed):
                await big.send_frame(P.frame_header(0, 1, 640, 480), b"x" * (P.MAX_MESSAGE_BYTES + 1))
                await big.recv(timeout=2)
            unity = await connect("unity", url)
            await unity.send(P.state(0, [{"id": 0, "pos": [0, 0, 0]}]))
            assert (await other.recv(timeout=2))["type"] == "state"
    run(scenario())


def test_client_waits_for_a_hub_that_starts_later():
    async def scenario():
        port = free_port()
        url = f"ws://127.0.0.1:{port}"
        client = HubClient("control", url, reconnect=True, retry_delay=0.1)
        connecting = asyncio.create_task(client.connect())
        await asyncio.sleep(0.4)
        assert not connecting.done()
        server = await start(Hub(), "127.0.0.1", port)
        try:
            await asyncio.wait_for(connecting, 3)
            assert client.client_id is not None
            await client.close()
        finally:
            server.close()
            await server.wait_closed()
    run(scenario())


def test_client_without_reconnect_fails_fast():
    async def scenario():
        with pytest.raises(OSError):
            await HubClient("control", f"ws://127.0.0.1:{free_port()}").connect()
    run(scenario())


def test_client_reconnects_after_the_hub_restarts():
    async def scenario():
        port = free_port()
        url = f"ws://127.0.0.1:{port}"
        server = await start(Hub(), "127.0.0.1", port)
        control = await HubClient("control", url, reconnect=True, retry_delay=0.1).connect()

        # recv y send a la vez, como en control: las dos notan la caída y solo una reconecta
        received = asyncio.create_task(control.recv(timeout=None))
        server.close()
        await server.wait_closed()
        await asyncio.sleep(0.3)
        server = await start(Hub(), "127.0.0.1", port)
        try:
            await control.send(P.command([{"id": 0, "velocity": [1, 0, 0]}]))
            unity = await HubClient("unity", url).connect()
            await unity.send(P.state(1.0, [{"id": 0, "pos": [0, 10, 0]}]))
            msg = await asyncio.wait_for(received, 3)
            assert msg["type"] == "state"
            assert control.reconnects == 1
            await control.close()
            await unity.close()
        finally:
            server.close()
            await server.wait_closed()
    run(scenario())


def test_rejected_second_control_keeps_retrying_until_the_first_leaves():
    async def scenario():
        async with running_hub() as (_, url):
            first = await connect("control", url, "control-A")
            second = HubClient("control", url, name="control-B", reconnect=True, retry_delay=0.1)
            task = asyncio.create_task(second.connect())
            await asyncio.sleep(0.4)
            assert not task.done()
            await first.close()
            await asyncio.wait_for(task, 3)
            await second.close()
    run(scenario())


def test_rejection_without_reconnect_raises():
    async def scenario():
        async with running_hub() as (_, url):
            await connect("control", url)
            with pytest.raises(HubError):
                await HubClient("control", url).connect()
    run(scenario())


def test_fake_unity_hovers_when_commands_stop():
    unity = FakeUnity(n_drones=2, manual={1})
    unity.apply_command(P.command([{"id": 0, "velocity": [2, 0, 0]}]))
    unity.drones[1]["vel"] = [1.0, 0.0, 0.0]         # el manual se mueve con su joystick
    unity.integrate(0.1)
    assert unity.drones[0]["vel"] == [2, 0, 0]
    unity.last_command_ms[0] -= 1000                  # pasó 1 s sin órdenes
    unity.integrate(0.1)
    assert unity.drones[0]["vel"] == [0.0, 0.0, 0.0]
    assert unity.drones[1]["vel"] == [1.0, 0.0, 0.0]  # al manual no le aplica
