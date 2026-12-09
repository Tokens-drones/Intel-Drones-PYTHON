"""fake_unity --video: los frames salen de un video, con cabecera válida del protocolo."""
import asyncio

import pytest

import protocol as P
from sim.fake_unity import FakeUnity

cv2 = pytest.importorskip("cv2")
np = pytest.importorskip("numpy")

W, H, N_FRAMES = 160, 120, 12


def _make_video(path):
    """Video sintético: cada frame tiene un brillo distinto para distinguirlos."""
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (W, H))
    assert out.isOpened() == True
    for k in range(N_FRAMES):
        out.write(np.full((H, W, 3), 20 * k, dtype=np.uint8))
    out.release()


class RecordingHub:
    """Hub falso: guarda los frames que manda fake_unity ya empaquetados con el protocolo."""

    def __init__(self, stop, wanted):
        self.raw, self.stop, self.wanted = [], stop, wanted

    async def send_frame(self, header, image):
        self.raw.append(P.encode_frame(header, image))
        if len(self.raw) >= self.wanted:
            self.stop.set()


def _capture(unity, wanted):
    async def scenario():
        stop = asyncio.Event()
        hub = RecordingHub(stop, wanted)
        await asyncio.wait_for(unity.send_frames(hub, stop), 20)
        return [P.decode_frame(r) for r in hub.raw]
    return asyncio.run(scenario())


def _mean_gray(jpeg):
    return float(cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_GRAYSCALE).mean())


def test_video_frames_have_valid_header_and_resized_jpeg(tmp_path):
    video = tmp_path / "v.avi"
    _make_video(video)
    unity = FakeUnity(n_drones=3, fps=100.0, width=96, height=64, video=video)
    frames = _capture(unity, 6)
    assert len(frames) == 6
    for header, image in frames:
        for key in ("drone_id", "frame_id", "width", "height", "encoding", "ts",
                    "cam_pos", "cam_rot", "fov"):
            assert key in header
        assert (header["width"], header["height"], header["encoding"]) == (96, 64, "jpeg")
        decoded = cv2.imdecode(np.frombuffer(image, dtype=np.uint8), cv2.IMREAD_COLOR)
        assert decoded.shape[:2] == (64, 96)          # redimensionado a --width/--height
    assert [h["drone_id"] for h, _ in frames] == [0, 1, 2, 0, 1, 2]


def test_video_loops_and_drones_are_offset(tmp_path):
    video = tmp_path / "v.avi"
    _make_video(video)
    unity = FakeUnity(n_drones=3, fps=100.0, width=W, height=H, video=video)
    # 3 drones x 10 vueltas: pasa de largo el final del video (12 frames) sin fallar
    frames = _capture(unity, 30)
    first_of_each = [_mean_gray(img) for _, img in frames[:3]]
    assert len(set(round(g) for g in first_of_each)) == 3   # desfase: no es la misma imagen
    assert len(frames) == 30


def test_missing_video_fails_clearly(tmp_path):
    with pytest.raises(ValueError):
        FakeUnity(n_drones=1, video=tmp_path / "no_existe.mp4")
