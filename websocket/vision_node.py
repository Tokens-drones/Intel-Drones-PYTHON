"""Nodo de visión conectado al hub: recibe frames, corre el detector y manda detecciones.

Con el detector real (YOLO + OpenVINO de nodo_vision/):
    python vision_node.py --url ws://localhost:8766

El detector solo necesita un método `detect_candidates(frame_bgr) -> list[dict]` con
"confidence" y "bounding_box", que es la interfaz de nodo_vision/detector.py.
Si además tiene `set_mission(description)`, se le pasa el texto de cada misión que llega
(ej. "Persona con chaqueta naranja, cuadrante Norte") para que pueda filtrar por él.
sim/fake_vision.py usa este mismo loop con un detector falso.
"""
import argparse
import asyncio
import logging
import sys
import time
from pathlib import Path

from websockets.exceptions import ConnectionClosed

import protocol as P
from client import HubClient

log = logging.getLogger("vision")

try:
    import cv2
    import numpy as np
except ImportError:          # el detector falso no necesita decodificar la imagen
    cv2 = None


def _native(x):
    """Escalares de numpy (np.float32, np.int64) -> float/int de Python."""
    return x.item() if hasattr(x, "item") else x


def normalize_detections(dets):
    """Deja las detecciones con tipos nativos para que pasen la validación del protocolo.
    Una detección mal formada se descarta sola; las demás del frame se conservan."""
    out = []
    for d in dets:
        try:
            d = dict(d)
            d.setdefault("class", "person")
            d["confidence"] = _native(d["confidence"])
            d["bounding_box"] = [_native(v) for v in d["bounding_box"]]
            P.validate(P.detections(0, 0, [d]))
        except (TypeError, ValueError, KeyError, P.ProtocolError) as e:
            log.warning("se descarta una detección mal formada (%r): %s", d, e)
            continue
        out.append(d)
    return out


def apply_mission(detector, description):
    """Pasa la misión al detector si sabe usarla; un error ahí no debe tumbar el nodo."""
    log.info("misión: %s", description)
    set_mission = getattr(detector, "set_mission", None)
    if not callable(set_mission):
        return
    try:
        set_mission(description)
    except Exception:
        log.exception("el detector falló al recibir la misión")


def decode_jpeg(image_bytes):
    if cv2 is None:
        return None
    return cv2.imdecode(np.frombuffer(image_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)


async def run(detector, url, name="vision", stop=None, reconnect=False):
    """Loop principal. `stop` (asyncio.Event) permite detenerlo desde demo.py o tests.
    Con reconnect=True espera al hub y se reconecta solo si se cae."""
    async with HubClient(P.VISION, url, name=name, reconnect=reconnect) as hub:
        log.info("conectado como %s (id %s)", name, hub.client_id)
        while stop is None or not stop.is_set():
            try:
                msg = await hub.recv(timeout=0.5)
            except asyncio.TimeoutError:
                continue
            except ConnectionClosed:
                log.warning("el hub cerró la conexión")
                break
            except P.ProtocolError as e:
                log.warning("mensaje inválido del hub: %s", e)
                continue
            if msg["type"] == P.MISSION:
                apply_mission(detector, msg["description"])
                continue
            if msg["type"] != P.FRAME:
                continue

            frame = decode_jpeg(msg["image"])
            if frame is None and cv2 is not None:
                log.warning("frame %s del dron %s no se pudo decodificar",
                            msg["frame_id"], msg["drone_id"])
                dets = []
                t_ms = 0.0
            else:
                t0 = time.perf_counter()
                try:
                    dets = normalize_detections(
                        await asyncio.to_thread(detector.detect_candidates, frame))
                except Exception:
                    # Un frame raro no debe tumbar el nodo: se responde vacío y se sigue
                    log.exception("el detector falló con el frame %s del dron %s",
                                  msg["frame_id"], msg["drone_id"])
                    dets = []
                t_ms = (time.perf_counter() - t0) * 1000.0

            size = (msg["width"], msg["height"]) if "width" in msg and "height" in msg else None
            try:
                reply = P.detections(msg["drone_id"], msg["frame_id"], dets,
                                     image_size=size, inference_ms=t_ms)
                P.validate(reply)
            except (P.ProtocolError, ValueError) as e:
                # El detector devolvió algo fuera del protocolo (ej. tipos de numpy)
                log.warning("detecciones inválidas del detector (%s); se manda vacío", e)
                reply = P.detections(msg["drone_id"], msg["frame_id"], [],
                                     image_size=size, inference_ms=t_ms)
            await hub.send(reply)


def main():
    ap = argparse.ArgumentParser(description="Nodo de visión (YOLO + OpenVINO) conectado al hub")
    ap.add_argument("--url", default=f"ws://localhost:{P.DEFAULT_PORT}")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    if cv2 is None:
        sys.exit("vision_node.py necesita OpenCV para decodificar los JPEG: pip install opencv-python")

    vision_dir = Path(__file__).resolve().parent.parent / "nodo_vision"
    sys.path.insert(0, str(vision_dir))
    from detector import VisionDetector          # noqa: E402  (vive en nodo_vision/)

    # El detector carga el modelo con rutas relativas a nodo_vision/
    import os
    os.chdir(vision_dir)
    asyncio.run(run(VisionDetector(), args.url, reconnect=True))


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
