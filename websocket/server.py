"""Hub WebSocket: un solo servidor al que se conectan Unity, visión y control central.

Cada cliente manda primero un "hello" con su rol y después el hub reenvía cada mensaje
según su tipo:

    state       unity   -> control, monitor
    frame       unity   -> UN cliente de visión libre (binario, el más reciente por dron)
    detections  vision  -> control, unity, monitor   (+ la pose de cámara del frame)
    command     control -> unity, monitor
    mission     todos   -> control, unity, vision, monitor

Frames: el hub guarda **solo el frame más reciente de cada dron**. Si visión va lenta,
los frames viejos se descartan en lugar de hacer fila; así la latencia no crece. Cada
cliente de visión tiene como máximo un frame "en vuelo": recibe el siguiente cuando
responde con sus detecciones (o cuando pasa `vision_timeout` sin respuesta). Un frame
que espera más de `max_frame_age` se descarta (su pose de cámara ya no sirve). Con varios
clientes de visión conectados, los frames se reparten entre los que estén libres.

Uso:
    python server.py                    # solo esta computadora (127.0.0.1:8766)
    python server.py --host 0.0.0.0     # acepta a Unity/visión/control de otras computadoras
    python server.py --port 9000 --stats-every 2
"""
import argparse
import asyncio
import logging
import statistics
from collections import deque
from dataclasses import dataclass, field
from itertools import count

from websockets.asyncio.server import broadcast, serve
from websockets.exceptions import ConnectionClosed

import protocol as P

log = logging.getLogger("hub")

# Si un cliente deja de leer, sus mensajes se acumulan en su buffer de escritura
# (broadcast no espera). Por encima de este tamaño se le dejan de mandar mensajes hasta
# que vacíe su buffer: para tiempo real vale más el siguiente mensaje que uno viejo.
MAX_CLIENT_BUFFER = 1024 * 1024

# Quién puede mandar cada tipo de mensaje y a qué roles se reenvía
SENDERS = {
    P.STATE: {P.UNITY},
    P.DETECTIONS: {P.VISION},
    P.COMMAND: {P.CONTROL},
    P.MISSION: P.ROLES,
}
ROUTES = {
    P.STATE: (P.CONTROL, P.MONITOR),
    P.DETECTIONS: (P.CONTROL, P.UNITY, P.MONITOR),
    P.COMMAND: (P.UNITY, P.MONITOR),
    P.MISSION: (P.CONTROL, P.UNITY, P.VISION, P.MONITOR),
}


@dataclass
class Client:
    id: int
    role: str
    name: str
    ws: object
    # Cabeceras de los últimos frames mandados a este cliente de visión, para pegar la
    # pose de cámara también a respuestas tardías (después de un timeout)
    sent_headers: deque = field(default_factory=lambda: deque(maxlen=8))


@dataclass
class InFlight:
    header: dict
    sent_ms: float


@dataclass
class Stats:
    frames_in: int = 0
    frames_to_vision: int = 0
    frames_dropped: int = 0          # reemplazados por uno más nuevo antes de llegar a visión
    frames_expired: int = 0          # esperaron más de max_frame_age sin visión libre
    stale_detections: int = 0        # respuestas de visión a un frame que ya había expirado
    vision_timeouts: int = 0
    detections: int = 0
    states: int = 0
    commands: int = 0
    missions: int = 0
    errors: int = 0
    skipped_slow_client: int = 0     # mensajes no enviados porque el cliente no estaba leyendo
    vision_rtt_ms: deque = field(default_factory=lambda: deque(maxlen=500))

    def snapshot(self):
        rtt = list(self.vision_rtt_ms)
        out = {k: v for k, v in self.__dict__.items() if k != "vision_rtt_ms"}
        if rtt:
            rtt_sorted = sorted(rtt)
            out["vision_rtt_ms_avg"] = round(statistics.fmean(rtt), 2)
            out["vision_rtt_ms_p95"] = round(rtt_sorted[int(0.95 * (len(rtt_sorted) - 1))], 2)
        return out


class Hub:
    def __init__(self, vision_timeout=2.0, hello_timeout=5.0, max_frame_age=1.0):
        self.vision_timeout_ms = vision_timeout * 1000.0
        self.max_frame_age_ms = max_frame_age * 1000.0
        self.hello_timeout = hello_timeout
        self.clients = {}            # ws -> Client
        self.pending = {}            # drone_id -> (llegada_ms, header, bytes crudos)
        self.in_flight = {}          # ws de visión -> InFlight
        self.mission = None          # última misión, se reenvía a quien se conecte después
        self.stats = Stats()
        self._ids = count(1)

    # ------------------------------------------------------------ conexión

    async def handler(self, ws):
        client = await self._handshake(ws)
        if client is None:
            return
        try:
            async for raw in ws:
                try:
                    if isinstance(raw, bytes):
                        self._on_frame(client, raw)
                    else:
                        self._on_json(client, P.decode_json(raw))
                except P.ProtocolError as e:
                    self.stats.errors += 1
                    log.warning("mensaje inválido de %s: %s", client.name, e)
                    await self._send_error(ws, str(e))
                except ConnectionClosed:
                    raise
                except Exception:
                    # Un bug del hub con un mensaje raro no debe tirar la conexión del cliente
                    self.stats.errors += 1
                    log.exception("error interno procesando un mensaje de %s", client.name)
                    await self._send_error(ws, "error interno del hub procesando el mensaje")
        except ConnectionClosed:
            pass
        finally:
            self.clients.pop(ws, None)
            lost = self.in_flight.pop(ws, None)
            log.info("desconectado %s (%s)%s", client.name, client.role,
                     f", se perdió frame {lost.header['frame_id']}" if lost else "")
            self._dispatch_frames()

    async def _handshake(self, ws):
        try:
            raw = await asyncio.wait_for(ws.recv(), self.hello_timeout)
            if isinstance(raw, bytes):
                raise P.ProtocolError('el primer mensaje debe ser un "hello" en JSON')
            msg = P.decode_json(raw)
            if msg["type"] != P.HELLO:
                raise P.ProtocolError('el primer mensaje debe ser un "hello"')
        except (asyncio.TimeoutError, ConnectionClosed):
            return None
        except P.ProtocolError as e:
            await self._send_error(ws, str(e))
            await ws.close(code=1008, reason="hello inválido")
            return None

        version = msg.get("version", P.PROTOCOL_VERSION)
        if version != P.PROTOCOL_VERSION:
            await self._send_error(ws, f"versión de protocolo {version!r} no soportada; "
                                       f"el hub usa la {P.PROTOCOL_VERSION}")
            await ws.close(code=1008, reason="versión incompatible")
            return None
        role = msg["role"]
        if role == P.CONTROL and any(c.role == P.CONTROL for c in self.clients.values()):
            # Dos controles mandarían comandos contradictorios a los mismos drones
            await self._send_error(ws, "ya hay un cliente de control conectado")
            await ws.close(code=1008, reason="control duplicado")
            return None
        cid = next(self._ids)
        name = msg.get("name")
        client = Client(cid, role, name if isinstance(name, str) and name else f"{role}-{cid}", ws)
        # El welcome va ANTES de registrar al cliente: así ningún mensaje reenviado
        # (state, frames) le puede llegar antes que el welcome.
        try:
            await ws.send(P.encode_json({"type": P.WELCOME, "client_id": cid, "role": role,
                                         "version": P.PROTOCOL_VERSION}))
            if self.mission and role in ROUTES[P.MISSION]:
                await ws.send(P.encode_json(self.mission))
        except ConnectionClosed:
            return None
        self.clients[ws] = client
        log.info("conectado %s (%s)", client.name, role)
        if role == P.VISION:
            self._dispatch_frames()
        return client

    # ------------------------------------------------------------ mensajes JSON

    def _on_json(self, client, msg):
        kind = msg["type"]
        if kind not in ROUTES:
            raise P.ProtocolError(f'tipo "{kind}" no se puede enviar al hub')
        if client.role not in SENDERS[kind]:
            raise P.ProtocolError(f'un cliente "{client.role}" no puede mandar "{kind}"')

        if kind == P.DETECTIONS:
            self._on_detections(client, msg)
        elif kind == P.STATE:
            self.stats.states += 1
        elif kind == P.COMMAND:
            self.stats.commands += 1
        elif kind == P.MISSION:
            self.stats.missions += 1
            self.mission = msg
            log.info("misión: %s", msg["description"])

        msg["ts_hub"] = P.now_ms()
        self._send_to_roles(ROUTES[kind], P.encode_json(msg), exclude=client.ws)

    def _on_detections(self, client, msg):
        self.stats.detections += 1
        key = (msg["drone_id"], msg["frame_id"])
        # Pose de la cámara y metadatos del frame, para pasar la caja 2D a 3D
        for h in client.sent_headers:
            if (h["drone_id"], h["frame_id"]) == key:
                msg["frame"] = {k: v for k, v in h.items() if k != "type"}
                break

        flight = self.in_flight.get(client.ws)
        if flight is None or (flight.header["drone_id"], flight.header["frame_id"]) != key:
            # Respuesta tardía a un frame que ya expiró: se reenvía igual, pero si este
            # cliente tiene otro frame asignado, sigue ocupado con ese.
            self.stats.stale_detections += 1
            return
        del self.in_flight[client.ws]
        rtt = P.mono_ms() - flight.sent_ms
        self.stats.vision_rtt_ms.append(rtt)
        msg["vision_rtt_ms"] = round(rtt, 2)
        self._dispatch_frames()

    # ------------------------------------------------------------ frames

    def _on_frame(self, client, raw):
        if client.role != P.UNITY:
            raise P.ProtocolError('solo "unity" puede mandar frames')
        header, _ = P.decode_frame(raw)
        self.stats.frames_in += 1
        if header["drone_id"] in self.pending:
            self.stats.frames_dropped += 1
        self.pending[header["drone_id"]] = (P.mono_ms(), header, raw)
        self._dispatch_frames()

    def _dispatch_frames(self):
        """Manda frames pendientes a los clientes de visión libres (el más viejo primero)."""
        now = P.mono_ms()
        for drone_id in [d for d, (t, _, _) in self.pending.items() if now - t > self.max_frame_age_ms]:
            del self.pending[drone_id]          # pose de cámara demasiado vieja para servir
            self.stats.frames_expired += 1
        for c in self._clients_with_role(P.VISION):
            flight = self.in_flight.get(c.ws)
            if flight is not None:
                if now - flight.sent_ms < self.vision_timeout_ms:
                    continue
                self.stats.vision_timeouts += 1
                log.warning("%s no respondió el frame %s del dron %s; se libera",
                            c.name, flight.header["frame_id"], flight.header["drone_id"])
                del self.in_flight[c.ws]
            if not self.pending:
                return
            if _write_buffer_size(c.ws) > MAX_CLIENT_BUFFER:
                # No está leyendo: no se le asigna frame (se quedaría "en vuelo" sin llegar)
                self.stats.skipped_slow_client += 1
                continue
            drone_id = min(self.pending, key=lambda d: self.pending[d][0])
            _, header, raw = self.pending.pop(drone_id)
            self.in_flight[c.ws] = InFlight(header, now)
            c.sent_headers.append(header)
            self._broadcast([c], raw)
            self.stats.frames_to_vision += 1

    # ------------------------------------------------------------ utilidades

    def _clients_with_role(self, role):
        return [c for c in self.clients.values() if c.role == role]

    def _send_to_roles(self, roles, text, exclude=None):
        self._broadcast([c for c in self.clients.values()
                         if c.role in roles and c.ws is not exclude], text)

    def _broadcast(self, clients, message):
        targets = []
        for c in clients:
            if _write_buffer_size(c.ws) > MAX_CLIENT_BUFFER:
                self.stats.skipped_slow_client += 1
                continue
            targets.append(c.ws)
        if targets:
            broadcast(targets, message)

    async def _send_error(self, ws, reason):
        try:
            await ws.send(P.encode_json({"type": P.ERROR, "reason": reason}))
        except ConnectionClosed:
            pass

    async def report_stats(self, every):
        while True:
            await asyncio.sleep(every)
            self._dispatch_frames()          # libera visiones colgadas aunque no lleguen frames
            snap = self.stats.snapshot()
            roles = {}
            for c in self.clients.values():
                roles[c.role] = roles.get(c.role, 0) + 1
            snap["clients"] = roles
            log.info("stats %s", snap)
            self._send_to_roles((P.MONITOR,), P.encode_json({"type": P.STATS, **snap, "ts": P.now_ms()}))


def _write_buffer_size(ws):
    transport = getattr(ws, "transport", None)
    try:
        return transport.get_write_buffer_size() if transport is not None else 0
    except Exception:
        return 0


async def start(hub, host="127.0.0.1", port=P.DEFAULT_PORT):
    """Arranca el servidor y lo regresa (para usarlo desde tests o demo.py)."""
    return await serve(hub.handler, host, port, max_size=P.MAX_MESSAGE_BYTES,
                       ping_interval=20, ping_timeout=20)


async def main():
    ap = argparse.ArgumentParser(description="Hub WebSocket del enjambre de drones")
    ap.add_argument("--host", default="127.0.0.1",
                    help="127.0.0.1 = solo esta computadora; 0.0.0.0 = también otras de la red")
    ap.add_argument("--port", type=int, default=P.DEFAULT_PORT)
    ap.add_argument("--vision-timeout", type=float, default=2.0,
                    help="segundos sin respuesta de visión antes de mandarle otro frame")
    ap.add_argument("--max-frame-age", type=float, default=1.0,
                    help="segundos que un frame puede esperar a visión antes de descartarse")
    ap.add_argument("--stats-every", type=float, default=5.0)
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    hub = Hub(vision_timeout=args.vision_timeout, max_frame_age=args.max_frame_age)
    server = await start(hub, args.host, args.port)
    log.info("hub escuchando en ws://%s:%d", args.host, args.port)
    if args.host in ("127.0.0.1", "localhost"):
        log.info("solo acepta clientes de esta computadora; si Unity u otro módulo corre en "
                 "otra, arranca con --host 0.0.0.0 y conéctalo a ws://<IP de esta máquina>:%d",
                 args.port)
    async with server:
        await hub.report_stats(args.stats_every)


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
