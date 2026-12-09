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


# ---------------------------------------------------------------- regresiones de la revisión

def test_wrong_field_types_get_error_and_keep_connection_open():
    import json
    import struct

    async def scenario():
        async with running_hub() as (hub, url):
            unity = await connect("unity", url)
            control = await connect("control", url)
            raw = json.dumps({"type": "frame", "drone_id": [1], "frame_id": 1}).encode()
            await unity._ws.send(struct.pack(">I", len(raw)) + raw + b"jpeg")
            assert (await unity.recv(timeout=2))["type"] == "error"
            await unity._ws.send('{"type":"state","t":0,"drones":[{"id":0,"pos":[0,0,0],"mode":["auto"]}]}')
            assert (await unity.recv(timeout=2))["type"] == "error"
            await unity.send(STATE)                   # la conexión sigue viva
            assert (await control.recv(timeout=2))["type"] == "state"
            assert hub.stats.errors == 2
    run(scenario())


def test_internal_error_does_not_close_connection():
    async def scenario():
        async with running_hub() as (hub, url):
            unity = await connect("unity", url)
            control = await connect("control", url)
            original = hub._on_frame

            def broken(client, raw):
                hub._on_frame = original
                raise RuntimeError("bug simulado")
            hub._on_frame = broken
            await unity.send_frame(*frame(0, 1))
            assert (await unity.recv(timeout=2))["type"] == "error"
            await unity.send(STATE)
            assert (await control.recv(timeout=2))["type"] == "state"
    run(scenario())


def test_client_that_drops_during_welcome_is_not_registered():
    from websockets.exceptions import ConnectionClosed

    from server import Hub

    class DropsOnSend:
        async def recv(self):
            return P.encode_json(P.hello("vision"))

        async def send(self, _):
            raise ConnectionClosed(None, None)

        async def close(self, *args, **kwargs):
            pass

    async def scenario():
        hub = Hub()
        assert await hub._handshake(DropsOnSend()) is None
        assert hub.clients == {}
    run(scenario())


def test_welcome_is_always_the_first_message_while_state_floods():
    async def scenario():
        async with running_hub() as (_, url):
            unity = await connect("unity", url)
            stop = asyncio.Event()

            async def flood():
                while not stop.is_set():
                    await unity.send(STATE)
                    await asyncio.sleep(0)
            task = asyncio.create_task(flood())
            try:
                for _ in range(20):
                    c = await connect("control", url)     # HubError si llega state antes
                    await c.close()
            finally:
                stop.set()
                await task
    run(scenario())


def test_late_reply_does_not_free_vision_busy_with_newer_frame():
    async def scenario():
        async with running_hub(vision_timeout=0.2) as (hub, url):
            unity = await connect("unity", url)
            vision = await connect("vision", url)
            control = await connect("control", url)
            await unity.send_frame(*frame(0, 1))
            await vision.recv(timeout=2)
            await asyncio.sleep(0.3)                  # el frame 1 expira en visión
            await unity.send_frame(*frame(0, 2))
            assert (await vision.recv(timeout=2))["frame_id"] == 2
            await unity.send_frame(*frame(0, 3))

            await vision.send(P.detections(0, 1, []))  # respuesta tardía al frame 1
            late = await control.recv(timeout=2)
            assert late["frame_id"] == 1 and late["frame"]["frame_id"] == 1   # pose del frame 1
            assert "vision_rtt_ms" not in late
            assert await nothing_arrives(vision)      # sigue ocupado con el 2

            await vision.send(P.detections(0, 2, []))
            ok = await control.recv(timeout=2)
            assert ok["frame_id"] == 2 and ok["frame"]["frame_id"] == 2
            assert (await vision.recv(timeout=2))["frame_id"] == 3
            assert hub.stats.stale_detections == 1
    run(scenario())


def test_frames_older_than_max_age_are_not_sent_to_vision():
    async def scenario():
        async with running_hub(max_frame_age=0.2) as (hub, url):
            unity = await connect("unity", url)
            await unity.send_frame(*frame(0, 1))      # nadie de visión conectado
            await asyncio.sleep(0.3)
            vision = await connect("vision", url)
            assert await nothing_arrives(vision)
            assert hub.stats.frames_expired == 1
            await unity.send_frame(*frame(0, 2))
            assert (await vision.recv(timeout=2))["frame_id"] == 2
    run(scenario())


def test_client_that_stops_reading_is_skipped_not_buffered_forever():
    import server
    from server import Client, Hub

    class Transport:
        def __init__(self, size):
            self.size = size

        def get_write_buffer_size(self):
            return self.size

    class FakeWs:
        def __init__(self, size):
            self.transport = Transport(size)

    sent = []
    hub = Hub()
    slow, fast = FakeWs(server.MAX_CLIENT_BUFFER + 1), FakeWs(0)
    hub.clients = {slow: Client(1, "control", "lento", slow), fast: Client(2, "control", "rapido", fast)}
    original = server.broadcast
    server.broadcast = lambda targets, msg: sent.append(list(targets))
    try:
        hub._send_to_roles(("control",), "{}")
    finally:
        server.broadcast = original
    assert sent == [[fast]]
    assert hub.stats.skipped_slow_client == 1


def test_vision_that_stops_reading_does_not_take_frames():
    import server
    from server import Client, Hub

    class Transport:
        def __init__(self, size):
            self.size = size

        def get_write_buffer_size(self):
            return self.size

    class FakeWs:
        def __init__(self, size):
            self.transport = Transport(size)

    hub = Hub()
    slow, fast = FakeWs(server.MAX_CLIENT_BUFFER + 1), FakeWs(0)
    hub.clients = {slow: Client(1, "vision", "lenta", slow), fast: Client(2, "vision", "rapida", fast)}
    hub.pending = {0: (P.mono_ms(), {"drone_id": 0, "frame_id": 1}, b"raw")}
    sent = []
    original = server.broadcast
    server.broadcast = lambda targets, msg: sent.append(list(targets))
    try:
        hub._dispatch_frames()
    finally:
        server.broadcast = original
    assert sent == [[fast]]
    assert slow not in hub.in_flight and fast in hub.in_flight


def test_mission_reaches_vision_and_is_replayed_to_late_vision():
    async def scenario():
        async with running_hub() as (_, url):
            vision = await connect("vision", url)
            monitor = await connect("monitor", url)
            await monitor.send(P.mission("Persona con chaqueta naranja, cuadrante Norte"))
            msg = await vision.recv(timeout=2)
            assert msg["type"] == "mission" and "naranja" in msg["description"]
            late = await connect("vision", url)
            msg = await late.recv(timeout=2)
            assert msg["type"] == "mission" and "naranja" in msg["description"]
    run(scenario())
