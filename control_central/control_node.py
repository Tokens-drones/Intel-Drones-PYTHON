"""Nodo de control central conectado al hub WebSocket (rol "control").

    python3 control_node.py --url ws://127.0.0.1:8766 --width 90 --depth 60

Recibe "state" (Unity) y "detections" (visión), corre los agentes y manda "command".

La conexión la maneja `HubClient(..., reconnect=True)` (websocket/client.py): espera a que
el hub esté arriba y se reconecta solo si se cae. Solo puede haber un cliente de control a
la vez; si el hub rechaza la conexión por eso (p. ej. mientras todavía no detecta que el
control anterior se cayó, unos 40 s), el cliente reintenta. Las órdenes que se pierdan sin
conexión no se reenvían: el siguiente ciclo manda las nuevas.
"""
import argparse
import asyncio
import logging
import sys
from pathlib import Path

# protocol.py y client.py viven en ../websocket
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "websocket"))

import protocol as P                                    # noqa: E402
from client import HubClient                            # noqa: E402

from control_adapter import ControlAdapter              # noqa: E402
from coverage import load_polygon                       # noqa: E402
from coverage_report import format_gaps                 # noqa: E402
from obstacles import load_obstacles                    # noqa: E402

log = logging.getLogger("control")


async def listen(hub, adapter, stop):
    """Recibe del hub y alimenta al adaptador. recv() se reconecta solo si la conexión cae."""
    while not stop.is_set():
        try:
            msg = await hub.recv(timeout=0.5)
        except asyncio.TimeoutError:
            continue
        except P.ProtocolError as e:
            log.warning("mensaje inválido del hub: %s", e)
            continue
        kind = msg["type"]
        if kind == P.STATE:
            adapter.on_state(msg)
        elif kind == P.DETECTIONS:
            adapter.on_detections(msg)
        elif kind == P.MISSION:
            log.info("misión: %s", msg["description"])
        elif kind == P.ERROR:
            log.warning("el hub reportó un error: %s", msg.get("reason"))


async def send_commands(hub, adapter, hz, stop):
    """Un ciclo de control cada 1/hz segundos; manda la orden si hay alguna."""
    period, sent = 1.0 / hz, 0
    while not stop.is_set():
        await asyncio.sleep(period)
        commands = adapter.tick()
        if not commands:
            continue
        sent += 1
        try:
            await hub.send(P.command(commands, tick=sent))
        except P.ProtocolError as e:                    # una orden mal formada no debe tumbar el nodo
            log.error("orden inválida, no se envía: %s", e)


async def _until_stopped(coro, stop):
    """Corre `coro` hasta que termine o se active `stop`. Devuelve su resultado o None si se detuvo."""
    task = asyncio.create_task(coro)
    waiter = asyncio.create_task(stop.wait())
    await asyncio.wait({task, waiter}, return_when=asyncio.FIRST_COMPLETED)
    waiter.cancel()
    if not task.done():
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        return None
    return task.result()


async def run(url, adapter=None, stop=None, hz=10.0, retry_delay=1.0, **adapter_kwargs):
    """Conecta al hub y corre el control hasta que se active `stop`."""
    stop = stop or asyncio.Event()
    adapter = adapter or ControlAdapter(**adapter_kwargs)
    hub = HubClient(P.CONTROL, url, name="control-central", reconnect=True, retry_delay=retry_delay)
    try:
        if await _until_stopped(hub.connect(), stop) is None:
            return
        log.info("conectado al hub (id %s)", hub.client_id)
        tasks = [asyncio.create_task(listen(hub, adapter, stop)),
                 asyncio.create_task(send_commands(hub, adapter, hz, stop))]
        try:
            done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        finally:                                        # también con Ctrl+C: no dejar tareas colgadas
            for t in tasks:
                t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
        for t in done:
            if not t.cancelled():
                t.result()                              # si una falló, relanza la excepción
    finally:
        await hub.close()
        log.info("cobertura: %s", format_gaps(adapter.coverage_gaps()))


def main():
    ap = argparse.ArgumentParser(description="Control central (AgentPy) conectado al hub")
    ap.add_argument("--url", default=f"ws://127.0.0.1:{P.DEFAULT_PORT}")
    ap.add_argument("--hz", type=float, default=10.0)
    ap.add_argument("--width", type=float, default=90.0, help="ancho (X) del área de búsqueda, m")
    ap.add_argument("--depth", type=float, default=60.0, help="largo (Z) del área de búsqueda, m")
    ap.add_argument("--origin-x", type=float, default=0.0)
    ap.add_argument("--origin-z", type=float, default=0.0)
    ap.add_argument("--obstacles", help='JSON con los obstáculos: [{"center": [x, y, z], "size": [sx, sy, sz]}, ...]')
    ap.add_argument("--polygon", help="JSON con el terreno, [[x, z], ...] en metros (o lo que exporta Unity): "
                                      "los carriles se recortan a su envolvente convexa; ignora --width/--depth/--origin-*")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    try:
        asyncio.run(run(args.url, hz=args.hz, width=args.width, depth=args.depth,
                        origin=(args.origin_x, args.origin_z),
                        obstacles=load_obstacles(args.obstacles) if args.obstacles else None,
                        polygon=load_polygon(args.polygon) if args.polygon else None))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
