"""Regresiones de los clientes: nodo de visión y Unity falso."""
import asyncio

import protocol as P
import vision_node
from sim.fake_unity import FakeUnity
from tests.helpers import connect, frame, running_hub


class FlakyDetector:
    """Falla con el primer frame y después detecta normal."""

    def __init__(self):
        self.calls = 0

    def detect_candidates(self, _frame):
        self.calls += 1
        if self.calls == 1:
            raise RuntimeError("OpenVINO falló")
        return [{"confidence": 0.9, "bounding_box": [1, 2, 3, 4]}]


class BadTypesDetector:
    def detect_candidates(self, _frame):
        return [{"confidence": "0.9", "bounding_box": [1, 2, 3, 4]}]


def _run_vision_with(detector, n_frames):
    async def scenario():
        async with running_hub() as (_, url):
            unity = await connect("unity", url)
            control = await connect("control", url)
            stop = asyncio.Event()
            node = asyncio.create_task(vision_node.run(detector, url, stop=stop))
            await asyncio.sleep(0.2)
            got = []
            for fid in range(1, n_frames + 1):
                await unity.send_frame(*frame(0, fid, payload=b"no es jpeg"))
                got.append(await control.recv(timeout=3))
            stop.set()
            await node
            return got
    return asyncio.run(asyncio.wait_for(scenario(), 15))


def test_vision_node_survives_detector_exception(monkeypatch):
    monkeypatch.setattr(vision_node, "decode_jpeg", lambda _b: object())   # frame "válido"
    first, second = _run_vision_with(FlakyDetector(), 2)
    assert first["detections"] == []
    assert second["detections"][0]["confidence"] == 0.9


def test_vision_node_replaces_invalid_detections_with_empty(monkeypatch):
    monkeypatch.setattr(vision_node, "decode_jpeg", lambda _b: object())
    (reply,) = _run_vision_with(BadTypesDetector(), 1)
    assert reply["detections"] == []


def test_fake_unity_keeps_obeying_a_restarted_control():
    unity = FakeUnity(n_drones=1)
    unity.apply_command(P.command([{"id": 0, "velocity": [1, 0, 0]}], tick=5000))
    unity.apply_command(P.command([{"id": 0, "velocity": [0, 0, 2]}], tick=1))   # control reiniciado
    assert unity.drones[0]["vel"] == [0, 0, 2]
