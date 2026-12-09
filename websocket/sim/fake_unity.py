"""Unity falso: hace lo que hará la escena de Unity, para probar el hub sin Unity.

- Manda el estado de los drones ("state") a `--state-hz`.
- Manda un frame JPEG por dron a `--fps` (con la pose de la cámara en la cabecera).
  Con `--video RUTA` los frames salen de un video real (en ciclo) en vez de imágenes
  sintéticas, para probar el nodo de visión con personas de verdad.
- Aplica los comandos de velocidad que llegan de control e integra las posiciones.
  Si a un dron en auto no le llega comando en `COMMAND_TIMEOUT_S`, se queda flotando
  (así se debe comportar Unity si control se cae).
- Imprime las detecciones que recibe y la latencia captura -> detección.

Correr desde la carpeta websocket/:
    python -m sim.fake_unity --drones 3 --fps 5 --manual 2
    python -m sim.fake_unity --drones 3 --fps 5 --video ../nodo_vision/videoplayback.mp4
"""
import argparse
import asyncio
import logging
import statistics

import protocol as P
from client import HubClient
from sim.common import run_until_stop

log = logging.getLogger("fake_unity")

try:
    import cv2
    import numpy as np
except ImportError:
    cv2 = None

# JPEG mínimo de relleno si no hay OpenCV (el detector falso no lo decodifica)
PLACEHOLDER_JPEG = b"\xff\xd8\xff\xe0" + b"\x00" * 64 + b"\xff\xd9"

COMMAND_TIMEOUT_S = 0.5     # sin órdenes de control por más de esto, el dron frena


def render_jpeg(drone_id, frame_id, width, height, quality=80):
    """Imagen sintética: fondo con el número de dron y un rectángulo que se mueve."""
    if cv2 is None:
        return PLACEHOLDER_JPEG
    img = np.full((height, width, 3), (60, 90 + 40 * drone_id, 60), dtype=np.uint8)
    x = 20 + (frame_id * 7) % max(1, width - 80)
    cv2.rectangle(img, (x, height // 3), (x + 40, height // 3 + 90), (0, 140, 255), -1)
    cv2.putText(img, f"MAV {drone_id}  #{frame_id}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                0.8, (255, 255, 255), 2)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return buf.tobytes() if ok else PLACEHOLDER_JPEG


class VideoFrames:
    """Lee un video en ciclo infinito y entrega cada frame como JPEG.
    Cada dron usa su propia instancia (su propio cv2.VideoCapture), con un desfase de
    `offset` frames para que los drones no manden exactamente la misma imagen."""

    def __init__(self, path, offset=0):
        if cv2 is None:
            raise RuntimeError("--video necesita OpenCV: pip install opencv-python")
        self.cap = cv2.VideoCapture(str(path))
        if self.cap.isOpened() == False:
            raise ValueError(f"no se pudo abrir el video: {path}")
        self.total = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if offset > 0 and self.total > 0:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, offset % self.total)

    def next_jpeg(self, width, height, quality=80):
        ok, img = self.cap.read()
        if ok == False:                              # se acabó el video: volver a empezar
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, img = self.cap.read()
            if ok == False:
                raise ValueError("el video no tiene frames legibles")
        if img.shape[1] != width or img.shape[0] != height:
            img = cv2.resize(img, (width, height))
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
        if ok == False:
            raise ValueError("no se pudo codificar el frame a JPEG")
        return buf.tobytes()

    def close(self):
        self.cap.release()


class FakeUnity:
    def __init__(self, n_drones=3, fps=5.0, state_hz=10.0, width=640, height=480, manual=(),
                 video=None):
        self.fps, self.state_hz = fps, state_hz
        self.width, self.height = width, height
        self.drones = [{"id": i, "pos": [10.0 * i, 10.0 + 4 * i, 0.0], "vel": [0.0, 0.0, 0.0],
                        "mode": "manual" if i in manual else "auto"} for i in range(n_drones)]
        self.frame_ids = [0] * n_drones
        self.videos = None           # un lector de video por dron, si se pasó --video
        if video is not None:
            probe = VideoFrames(video)
            shift = probe.total // max(1, n_drones) if probe.total > 0 else 30
            probe.close()
            self.videos = [VideoFrames(video, offset=i * shift) for i in range(n_drones)]
        self.last_command_ms = {}    # id -> cuándo llegó su último comando (reloj monótono)
        self.t = 0.0
        self.latencies_ms = []       # captura del frame -> detección de vuelta en Unity
        self.received = {"detections": 0, "command": 0, "mission": 0}

    # ---------------------------------------------------------- tareas

    async def send_state(self, hub, stop):
        dt = 1.0 / self.state_hz
        while not stop.is_set():
            self.integrate(dt)
            self.t += dt
            await hub.send(P.state(round(self.t, 3), self.drones))
            await asyncio.sleep(dt)

    def integrate(self, dt):
        """Mueve los drones con su velocidad. Un dron en auto sin órdenes recientes flota."""
        now = P.mono_ms()
        for d in self.drones:
            last = self.last_command_ms.get(d["id"])
            if d["mode"] == "auto" and (last is None or now - last > COMMAND_TIMEOUT_S * 1000):
                d["vel"] = [0.0, 0.0, 0.0]          # control no responde: flotar
            d["pos"] = [p + v * dt for p, v in zip(d["pos"], d["vel"])]

    async def send_frames(self, hub, stop):
        period = 1.0 / (self.fps * len(self.drones))   # frames repartidos en el tiempo
        while not stop.is_set():
            for d in self.drones:
                if stop.is_set():
                    break
                i = d["id"]
                self.frame_ids[i] += 1
                if self.videos is None:
                    image = await asyncio.to_thread(render_jpeg, i, self.frame_ids[i],
                                                    self.width, self.height)
                else:
                    image = await asyncio.to_thread(self.videos[i].next_jpeg,
                                                    self.width, self.height)
                header = P.frame_header(i, self.frame_ids[i], self.width, self.height,
                                        cam_pos=d["pos"], cam_rot=[0.7071, 0.0, 0.0, 0.7071],
                                        fov=60.0)
                await hub.send_frame(header, image)
                await asyncio.sleep(period)

    async def listen(self, hub, stop):
        while not stop.is_set():
            try:
                msg = await hub.recv(timeout=0.5)
            except asyncio.TimeoutError:
                continue
            kind = msg["type"]
            if kind in self.received:
                self.received[kind] += 1
            if kind == P.COMMAND:
                self.apply_command(msg)
            elif kind == P.DETECTIONS:
                frame = msg.get("frame") or {}
                if "ts" in frame:
                    self.latencies_ms.append(P.now_ms() - frame["ts"])
                best = max((d["confidence"] for d in msg["detections"]), default=None)
                if best is not None:
                    log.info("dron %s frame %s: %d detección(es), mejor %.2f",
                             msg["drone_id"], msg["frame_id"], len(msg["detections"]), best)
            elif kind == P.MISSION:
                log.info("misión recibida: %s", msg["description"])

    def apply_command(self, msg):
        # Los comandos llegan en orden (una sola conexión TCP con el hub), así que se
        # aplica siempre el último. No se filtra por "tick": si control se reinicia,
        # su tick vuelve a 1 y sus órdenes deben seguir aplicándose.
        by_id = {d["id"]: d for d in self.drones}
        for c in msg["drones"]:
            d = by_id.get(c["id"])
            if d is not None and d["mode"] == "auto":   # en manual manda el joystick
                d["vel"] = list(c["velocity"])
                self.last_command_ms[d["id"]] = P.mono_ms()

    def summary(self):
        lat = sorted(self.latencies_ms)
        out = {**self.received, "frames_sent": sum(self.frame_ids)}
        if lat:
            out["capture_to_detection_ms_avg"] = round(statistics.fmean(lat), 1)
            out["capture_to_detection_ms_p95"] = round(lat[int(0.95 * (len(lat) - 1))], 1)
        return out

    async def run(self, url, stop, reconnect=False):
        async with HubClient(P.UNITY, url, name="fake-unity", reconnect=reconnect) as hub:
            await run_until_stop(stop, [c(hub, stop) for c in
                                        (self.send_state, self.send_frames, self.listen)], log)


async def _main(args):
    stop = asyncio.Event()
    sim = FakeUnity(args.drones, args.fps, args.state_hz, args.width, args.height,
                    set(args.manual), video=args.video)
    if args.duration:
        asyncio.get_running_loop().call_later(args.duration, stop.set)
    try:
        await sim.run(args.url, stop, reconnect=True)
    finally:
        log.info("resumen %s", sim.summary())


def main():
    ap = argparse.ArgumentParser(description="Unity falso para probar el hub")
    ap.add_argument("--url", default=f"ws://localhost:{P.DEFAULT_PORT}")
    ap.add_argument("--drones", type=int, default=3)
    ap.add_argument("--fps", type=float, default=5.0, help="frames por segundo POR dron")
    ap.add_argument("--state-hz", type=float, default=10.0)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--manual", type=int, nargs="*", default=[], help="ids de drones en modo manual")
    ap.add_argument("--video", default=None,
                    help="ruta de un video: los frames salen de él (en ciclo) en vez de color sólido")
    ap.add_argument("--duration", type=float, default=0, help="segundos (0 = hasta Ctrl+C)")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    try:
        asyncio.run(_main(args))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
