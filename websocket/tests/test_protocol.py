import pytest

import protocol as P


def test_frame_roundtrip_keeps_header_and_bytes():
    image = bytes(range(256)) * 10
    header = P.frame_header(2, 77, 640, 480, cam_pos=[1, 2, 3], cam_rot=[0, 0, 0, 1], fov=60)
    decoded, img = P.decode_frame(P.encode_frame(header, image))
    assert img == image
    assert decoded["type"] == "frame"
    assert decoded["drone_id"] == 2 and decoded["frame_id"] == 77
    assert decoded["cam_pos"] == [1, 2, 3]


@pytest.mark.parametrize("data", [b"", b"\x00\x00", b"\x00\x00\x00\x10{}", b"\x00\x00\x00\x02{}jpeg"])
def test_bad_binary_frames_raise(data):
    with pytest.raises(P.ProtocolError):
        P.decode_frame(data)


@pytest.mark.parametrize("text", [
    "no es json",
    "[1, 2]",
    '{"sin": "type"}',
    '{"type": "hello", "role": "piloto"}',
    '{"type": "state", "t": 0, "drones": [{"id": 0, "pos": [1, 2]}]}',
    '{"type": "state", "t": 0, "drones": [{"id": 0, "pos": [1, 2, 3], "mode": "turbo"}]}',
    '{"type": "command", "drones": [{"id": 0}]}',
    '{"type": "detections", "drone_id": 0, "frame_id": 1, "detections": [{"confidence": 0.5}]}',
])
def test_invalid_json_messages_raise(text):
    with pytest.raises(P.ProtocolError):
        P.decode_json(text)


def test_builders_produce_valid_messages():
    for msg in (P.hello("unity"),
                P.state(1.0, [{"id": 0, "pos": [0, 10, 0], "vel": [0, 0, 0], "mode": "auto"}]),
                P.detections(0, 5, [{"class": "person", "confidence": 0.8, "bounding_box": [1, 2, 3, 4]}],
                             image_size=(640, 480), inference_ms=12.3456),
                P.command([{"id": 0, "velocity": [1, 0, 0]}], tick=3),
                P.mission("Persona con chaqueta naranja, cuadrante Norte")):
        assert P.decode_json(P.encode_json(msg)) == msg


@pytest.mark.parametrize("text", [
    '{"type": "hello", "role": ["unity"]}',
    '{"type": "state", "t": 0, "drones": [{"id": 0, "pos": [1, 2, 3], "mode": ["auto"]}]}',
    '{"type": "state", "t": 0, "drones": [{"id": [0], "pos": [1, 2, 3]}]}',
    '{"type": "state", "t": 0, "drones": [{"id": 0, "pos": [1, true, 3]}]}',
    '{"type": "command", "drones": [{"id": {"a": 1}, "velocity": [1, 0, 0]}]}',
    '{"type": "detections", "drone_id": [1], "frame_id": 1, "detections": []}',
    '{"type": "detections", "drone_id": 1, "frame_id": "1", "detections": []}',
    '{"type": "detections", "drone_id": 1, "frame_id": 1, "detections": [{"confidence": "alta", "bounding_box": [1, 2, 3, 4]}]}',
])
def test_wrong_field_types_raise_protocol_error_not_type_error(text):
    with pytest.raises(P.ProtocolError):
        P.decode_json(text)


@pytest.mark.parametrize("const", ["NaN", "Infinity", "-Infinity"])
def test_nan_and_infinity_are_rejected(const):
    text = '{"type": "state", "t": %s, "drones": []}' % const
    with pytest.raises(P.ProtocolError):
        P.decode_json(text)


def test_frame_header_with_unhashable_drone_id_is_rejected():
    import json
    import struct
    raw = json.dumps({"type": "frame", "drone_id": [1], "frame_id": 1}).encode()
    with pytest.raises(P.ProtocolError):
        P.decode_frame(struct.pack(">I", len(raw)) + raw + b"jpeg")


def test_encoding_nan_fails_instead_of_sending_invalid_json():
    with pytest.raises(ValueError):
        P.encode_json({"type": "state", "t": float("nan"), "drones": []})


@pytest.mark.parametrize("text", [
    '{"type": "state", "t": "abc", "drones": []}',
    '{"type": "state", "t": null, "drones": []}',
    '{"type": "state", "t": 0, "drones": [{"id": 0, "pos": [0, 0, 0]}, {"id": 0, "pos": [1, 1, 1]}]}',
    '{"type": "command", "drones": [{"id": 1, "velocity": [0, 0, 0]}, {"id": 1, "velocity": [1, 0, 0]}]}',
])
def test_state_time_and_unique_ids_are_validated(text):
    with pytest.raises(P.ProtocolError):
        P.decode_json(text)


@pytest.mark.parametrize("extra", [{"width": 640}, {"height": 480}, {"width": 0, "height": 480},
                                   {"width": "640", "height": 480}])
def test_frame_width_and_height_go_together_and_are_positive(extra):
    with pytest.raises(P.ProtocolError):
        P.encode_frame({"drone_id": 0, "frame_id": 1, **extra}, b"jpeg")
