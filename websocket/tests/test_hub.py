"""Pruebas del hub con clientes reales sobre un puerto local."""
import asyncio

import pytest
from websockets.asyncio.client import connect as raw_connect

import protocol as P
from client import HubClient, HubError
from tests.helpers import connect, frame, nothing_arrives, running_hub

STATE = P.state(0.1, [{"id": 0, "pos": [0, 10, 0], "vel": [0, 0, 0], "mode": "auto"}])


def run(coro):
    return asyncio.run(asyncio.wait_for(coro, 10))


def test_first_message_must_be_hello():
    async def scenario():
        async with running_hub() as (_, url):
            async with raw_connect(url) as ws:
                await ws.send(P.encode_json(STATE))
                reply = P.decode_json(await ws.recv())
                assert reply["type"] == "error"
                with pytest.raises(Exception):
                    await ws.recv()            # el hub cierra la conexión
    run(scenario())


def test_unknown_role_is_rejected():
    async def scenario():
        async with running_hub() as (_, url):
            async with raw_connect(url) as ws:
                await ws.send('{"type": "hello", "role": "piloto"}')
                assert P.decode_json(await ws.recv())["type"] == "error"
    run(scenario())


def test_welcome_gives_client_id():
    async def scenario():
        async with running_hub() as (_, url):
            a = await connect("unity", url)
            b = await connect("control", url)
            assert a.client_id != b.client_id
    run(scenario())


def test_state_goes_to_control_and_monitor_only():
    async def scenario():
        async with running_hub() as (hub, url):
            unity = await connect("unity", url)
            control = await connect("control", url)
            monitor = await connect("monitor", url)
            vision = await connect("vision", url)
            await unity.send(STATE)
            for c in (control, monitor):
                msg = await c.recv(timeout=2)
                assert msg["type"] == "state" and msg["drones"][0]["pos"] == [0, 10, 0]
                assert "ts_hub" in msg
            assert await nothing_arrives(vision)
            assert await nothing_arrives(unity)       # no se regresa al que lo mandó
            assert hub.stats.states == 1
    run(scenario())


def test_frame_reaches_vision_intact_and_detections_carry_camera_pose():
    async def scenario():
        async with running_hub() as (_, url):
            unity = await connect("unity", url)
            vision = await connect("vision", url)
            control = await connect("control", url)
            header, img = frame(1, 42, payload=b"\xff\xd8 fake jpeg \xff\xd9")
            await unity.send_frame(header, img)

            got = await vision.recv(timeout=2)
            assert got["type"] == "frame" and got["drone_id"] == 1 and got["frame_id"] == 42
            assert got["image"] == img
            assert await nothing_arrives(control)     # los frames no van a control

            dets = [{"class": "person", "confidence": 0.81, "bounding_box": [1, 2, 3, 4]}]
            await vision.send(P.detections(1, 42, dets, image_size=(640, 480)))
            for c in (control, unity):
                msg = await c.recv(timeout=2)
                assert msg["type"] == "detections" and msg["detections"] == dets
                assert msg["frame"]["cam_pos"] == [1, 10, 0]
                assert msg["vision_rtt_ms"] >= 0
    run(scenario())


def test_only_latest_frame_per_drone_waits_while_vision_is_busy():
    async def scenario():
        async with running_hub() as (hub, url):
            unity = await connect("unity", url)
            vision = await connect("vision", url)
            for fid in (1, 2, 3):
                await unity.send_frame(*frame(0, fid))
            first = await vision.recv(timeout=2)
            assert first["frame_id"] == 1
            assert await nothing_arrives(vision)      # sigue ocupado con el 1
            await vision.send(P.detections(0, 1, []))
            nxt = await vision.recv(timeout=2)
            assert nxt["frame_id"] == 3                # el 2 se descartó
            assert hub.stats.frames_dropped == 1
    run(scenario())


def test_frames_from_different_drones_are_served_oldest_first():
    async def scenario():
        async with running_hub() as (_, url):
            unity = await connect("unity", url)
            vision = await connect("vision", url)
            await unity.send_frame(*frame(0, 1))
            await vision.recv(timeout=2)
            await unity.send_frame(*frame(2, 1))
            await unity.send_frame(*frame(1, 1))
            await asyncio.sleep(0.1)
            await vision.send(P.detections(0, 1, []))
            assert (await vision.recv(timeout=2))["drone_id"] == 2
            await vision.send(P.detections(2, 1, []))
            assert (await vision.recv(timeout=2))["drone_id"] == 1
    run(scenario())


def test_two_vision_clients_share_the_work():
    async def scenario():
        async with running_hub() as (_, url):
            unity = await connect("unity", url)
            v1 = await connect("vision", url)
            v2 = await connect("vision", url)
            await unity.send_frame(*frame(0, 1))
            await unity.send_frame(*frame(1, 1))
            a = await v1.recv(timeout=2)
            b = await v2.recv(timeout=2)
            assert {a["drone_id"], b["drone_id"]} == {0, 1}
    run(scenario())


def test_silent_vision_is_released_after_timeout():
    async def scenario():
        async with running_hub(vision_timeout=0.2) as (hub, url):
            unity = await connect("unity", url)
            vision = await connect("vision", url)
            await unity.send_frame(*frame(0, 1))
            await vision.recv(timeout=2)              # nunca responde
            await asyncio.sleep(0.3)
            await unity.send_frame(*frame(0, 2))
            assert (await vision.recv(timeout=2))["frame_id"] == 2
            assert hub.stats.vision_timeouts == 1
    run(scenario())


def test_vision_disconnect_mid_frame_does_not_block_others():
    async def scenario():
        async with running_hub() as (_, url):
            unity = await connect("unity", url)
            v1 = await connect("vision", url)
            await unity.send_frame(*frame(0, 1))
            await v1.recv(timeout=2)
            await v1.close()
            await unity.send_frame(*frame(0, 2))
            v2 = await connect("vision", url)
            assert (await v2.recv(timeout=2))["frame_id"] == 2
    run(scenario())


def test_wrong_role_cannot_send_and_gets_error():
    async def scenario():
        async with running_hub() as (hub, url):
            vision = await connect("vision", url)
            unity = await connect("unity", url)
            await vision.send(P.command([{"id": 0, "velocity": [1, 0, 0]}]))
            assert (await vision.recv(timeout=2))["type"] == "error"
            assert await nothing_arrives(unity)
            control = await connect("control", url)
            await control.send_frame(*frame(0, 1))
            assert (await control.recv(timeout=2))["type"] == "error"
            assert hub.stats.errors == 2
    run(scenario())


def test_invalid_message_does_not_kill_the_connection():
    async def scenario():
        async with running_hub() as (_, url):
            async with raw_connect(url) as ws:
                await ws.send(P.encode_json(P.hello("unity")))
                await ws.recv()
                await ws.send("esto no es json")
                assert P.decode_json(await ws.recv())["type"] == "error"
                control = await connect("control", url)
                await ws.send(P.encode_json(STATE))
                assert (await control.recv(timeout=2))["type"] == "state"
    run(scenario())


def test_commands_go_to_unity_in_order():
    async def scenario():
        async with running_hub() as (_, url):
            unity = await connect("unity", url)
            control = await connect("control", url)
            for tick in range(1, 51):
                await control.send(P.command([{"id": 0, "velocity": [tick, 0, 0]}], tick=tick))
            ticks = [(await unity.recv(timeout=2))["tick"] for _ in range(50)]
            assert ticks == list(range(1, 51))
    run(scenario())


def test_mission_is_replayed_to_clients_that_join_later():
    async def scenario():
        async with running_hub() as (_, url):
            monitor = await connect("monitor", url)
            await monitor.send(P.mission("Persona con chaqueta naranja, cuadrante Norte"))
            control = await connect("control", url)
            msg = await control.recv(timeout=2)
            assert msg["type"] == "mission" and "naranja" in msg["description"]
    run(scenario())


def test_client_raises_if_hub_rejects_hello():
    async def scenario():
        async with running_hub() as (_, url):
            client = HubClient("unity", url)
            client.role = "piloto"                    # se salta la validación local
            with pytest.raises((HubError, P.ProtocolError)):
                await client.connect()
    run(scenario())
