"""Regresiones de los clientes: nodo de visión y Unity falso."""
import asyncio

import pytest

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


class NumpyDetector:
    """Como YOLO real: escalares de numpy en lugar de float/int de Python."""

    def detect_candidates(self, _frame):
        import numpy as np
        return [{"confidence": np.float32(0.84), "bounding_box": [np.int64(412), np.int64(195),
                                                                  np.float32(489.5), np.int64(340)]}]


def test_vision_node_converts_numpy_types_instead_of_dropping(monkeypatch):
    monkeypatch.setattr(vision_node, "decode_jpeg", lambda _b: object())
    (reply,) = _run_vision_with(NumpyDetector(), 1)
    det = reply["detections"][0]
    assert abs(det["confidence"] - 0.84) < 1e-6
    assert det["bounding_box"] == [412, 195, 489.5, 340]
    assert det["class"] == "person"
    assert reply["image_size"] == [640, 480]


def test_normalize_drops_only_the_malformed_detection():
    good = {"confidence": 0.9, "bounding_box": [1, 2, 3, 4]}
    out = vision_node.normalize_detections([None, good, {"confidence": 0.5, "bounding_box": 7},
                                            {"bounding_box": [1, 2, 3, 4]}, ("a", "b")])
    assert out == [{**good, "class": "person"}]


class MissionDetector:
    def __init__(self, fail=False):
        self.missions = []
        self.fail = fail

    def set_mission(self, description):
        self.missions.append(description)
        if self.fail:
            raise RuntimeError("detector roto")

    def detect_candidates(self, _frame):
        return [{"confidence": 0.9, "bounding_box": [1, 2, 3, 4]}]


@pytest.mark.parametrize("fail", [False, True])
def test_vision_node_passes_mission_to_detector_and_keeps_working(monkeypatch, fail):
    monkeypatch.setattr(vision_node, "decode_jpeg", lambda _b: object())
    detector = MissionDetector(fail=fail)

    async def scenario():
        async with running_hub() as (_, url):
            unity = await connect("unity", url)
            control = await connect("control", url)
            stop = asyncio.Event()
            node = asyncio.create_task(vision_node.run(detector, url, stop=stop))
            await asyncio.sleep(0.2)
            await control.send(P.mission("Persona con chaqueta naranja"))
            await asyncio.sleep(0.2)
            await unity.send_frame(*frame(0, 1, payload=b"no es jpeg"))
            reply = await control.recv(timeout=3)
            stop.set()
            await node
            return reply

    reply = asyncio.run(asyncio.wait_for(scenario(), 15))
    assert detector.missions == ["Persona con chaqueta naranja"]
    assert reply["type"] == "detections" and len(reply["detections"]) == 1
