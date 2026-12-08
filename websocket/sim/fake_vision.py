"""Visión falsa: usa el mismo loop que vision_node.py pero con un detector que inventa
detecciones y tarda lo que tardaría YOLO. Sirve para probar el hub sin el modelo.

Correr desde la carpeta websocket/:
    python -m sim.fake_vision --latency-ms 35 --hit-rate 0.3
"""
import argparse
import asyncio
import logging
import random
import time

import protocol as P
import vision_node


class FakeDetector:
    """Misma interfaz que nodo_vision/detector.py: detect_candidates(frame) -> list[dict]."""

    def __init__(self, latency_ms=30.0, hit_rate=0.3, seed=None):
        self.latency_s = latency_ms / 1000.0
        self.hit_rate = hit_rate
        self.rng = random.Random(seed)

    def detect_candidates(self, frame_bgr):
        time.sleep(self.latency_s * self.rng.uniform(0.8, 1.2))   # corre en un hilo aparte
        if self.rng.random() > self.hit_rate:
            return []
        x, y = self.rng.randint(0, 560), self.rng.randint(0, 380)
        return [{"class": "person", "confidence": round(self.rng.uniform(0.30, 0.95), 3),
                 "bounding_box": [x, y, x + 60, y + 100]}]


def main():
    ap = argparse.ArgumentParser(description="Nodo de visión falso")
    ap.add_argument("--url", default=f"ws://localhost:{P.DEFAULT_PORT}")
    ap.add_argument("--latency-ms", type=float, default=30.0, help="tiempo simulado de inferencia")
    ap.add_argument("--hit-rate", type=float, default=0.3, help="probabilidad de ver a alguien")
    ap.add_argument("--name", default="fake-vision")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    try:
        asyncio.run(vision_node.run(FakeDetector(args.latency_ms, args.hit_rate), args.url, args.name,
                                    reconnect=True))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
