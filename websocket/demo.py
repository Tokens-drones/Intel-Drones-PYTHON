"""Demo en un solo comando: hub + Unity falso + visión falsa + control falso.

    python demo.py --seconds 10 --fps 10 --latency-ms 40

Al final imprime los contadores del hub y la latencia captura -> detección medida
desde el lado de Unity. Sirve para medir el hub y para la diapositiva de retos técnicos
(por ejemplo: cuántos frames se descartan si visión va más lento que la cámara).
"""
import argparse
import asyncio
import json
import logging

import vision_node
from server import Hub, start
from sim.fake_control import FakeControl
from sim.fake_unity import FakeUnity
from sim.fake_vision import FakeDetector


async def demo(args):
    hub = Hub()
    server = await start(hub, "127.0.0.1", args.port)
    url = f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}"
    stop = asyncio.Event()

    unity = FakeUnity(n_drones=args.drones, fps=args.fps)
    control = FakeControl()
    tasks = [asyncio.create_task(control.run(url, stop))]
    for k in range(args.vision_workers):
        det = FakeDetector(latency_ms=args.latency_ms, hit_rate=0.3, seed=k)
        tasks.append(asyncio.create_task(vision_node.run(det, url, name=f"fake-vision-{k}", stop=stop)))
    await asyncio.sleep(0.3)
    tasks.append(asyncio.create_task(unity.run(url, stop)))

    await asyncio.sleep(args.seconds)
    stop.set()
    await asyncio.gather(*tasks)
    server.close()
    await server.wait_closed()

    print("\n=== hub ===")
    print(json.dumps(hub.stats.snapshot(), indent=2, ensure_ascii=False))
    print("=== unity ===")
    print(json.dumps(unity.summary(), indent=2, ensure_ascii=False))


def main():
    ap = argparse.ArgumentParser(description="Demo del hub con los tres simuladores")
    ap.add_argument("--seconds", type=float, default=10)
    ap.add_argument("--drones", type=int, default=3)
    ap.add_argument("--fps", type=float, default=10, help="frames por segundo POR dron")
    ap.add_argument("--latency-ms", type=float, default=40, help="inferencia simulada")
    ap.add_argument("--vision-workers", type=int, default=1)
    ap.add_argument("--port", type=int, default=0, help="0 = puerto libre cualquiera")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING,
                        format="%(asctime)s %(name)s %(message)s")
    asyncio.run(demo(args))


if __name__ == "__main__":
    main()
