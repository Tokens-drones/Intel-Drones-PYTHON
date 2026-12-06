"""Control central falso: recibe estado y detecciones, manda comandos de velocidad.

Hace un patrullaje trivial (cada dron da vueltas alrededor de su punto inicial) solo
para cerrar el ciclo Unity -> control -> Unity. El control real es el SwarmModel de
control_central/ (rama control_central), que se conectará con el mismo HubClient.

Correr desde la carpeta websocket/:
    python -m sim.fake_control --hz 10
"""
import argparse
import asyncio
import logging
import math

import protocol as P
from client import HubClient
from sim.common import run_until_stop

log = logging.getLogger("fake_control")


class FakeControl:
    def __init__(self, hz=10.0, speed=2.0, radius=5.0):
        self.hz, self.speed, self.radius = hz, speed, radius
        self.drones = {}            # id -> último estado recibido
        self.homes = {}             # id -> posición cuando lo vimos por primera vez
        self.last_state_ms = 0.0    # si Unity deja de mandar estado, dejamos de mandar órdenes
        self.tick = 0
        self.received = {"state": 0, "detections": 0, "mission": 0}
        self.best_confidence = 0.0

    async def listen(self, hub, stop):
        while not stop.is_set():
            try:
                msg = await hub.recv(timeout=0.5)
            except asyncio.TimeoutError:
                continue
            kind = msg["type"]
            if kind in self.received:
                self.received[kind] += 1
            if kind == P.STATE:
                self.last_state_ms = P.now_ms()
                for d in msg["drones"]:
                    self.drones[d["id"]] = d
                    self.homes.setdefault(d["id"], list(d["pos"]))
            elif kind == P.DETECTIONS and msg["detections"]:
                best = max(d["confidence"] for d in msg["detections"])
                self.best_confidence = max(self.best_confidence, best)
                pose = (msg.get("frame") or {}).get("cam_pos")
                log.info("detección dron %s conf %.2f (cámara en %s)", msg["drone_id"], best, pose)
            elif kind == P.MISSION:
                log.info("misión: %s", msg["description"])

    async def send_commands(self, hub, stop):
        dt = 1.0 / self.hz
        while not stop.is_set():
            await asyncio.sleep(dt)
            if P.now_ms() - self.last_state_ms > 1000:
                continue                                  # Unity no está mandando estado
            cmds = []
            for i, d in self.drones.items():
                if d.get("mode") == "manual":
                    continue                              # no se le mandan órdenes
                hx, hy, hz = self.homes[i]
                a = self.tick * dt * self.speed / self.radius + i
                goal = (hx + self.radius * math.cos(a), hy, hz + self.radius * math.sin(a))
                vel = [round((g - p) * 1.0, 3) for g, p in zip(goal, d["pos"])]
                cmds.append({"id": i, "velocity": vel})
            if cmds:
                self.tick += 1
                await hub.send(P.command(cmds, tick=self.tick))

    async def run(self, url, stop, reconnect=False):
        async with HubClient(P.CONTROL, url, name="fake-control", reconnect=reconnect) as hub:
            await run_until_stop(stop, [self.listen(hub, stop), self.send_commands(hub, stop)], log)


async def _main(args):
    stop = asyncio.Event()
    ctl = FakeControl(args.hz)
    try:
        await ctl.run(args.url, stop, reconnect=True)
    finally:
        log.info("resumen %s, comandos enviados %d", ctl.received, ctl.tick)


def main():
    ap = argparse.ArgumentParser(description="Control central falso")
    ap.add_argument("--url", default=f"ws://localhost:{P.DEFAULT_PORT}")
    ap.add_argument("--hz", type=float, default=10.0)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    try:
        asyncio.run(_main(args))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
