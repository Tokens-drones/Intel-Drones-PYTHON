"""Cliente Python para el hub. Lo usan el nodo de visión, el control central y los simuladores.

Ejemplo (nodo de visión):

    async with HubClient("vision", url) as hub:
        async for msg in hub:
            if msg["type"] == "frame":
                dets = detector.detect_candidates(decodificar(msg["image"]))
                await hub.send(protocol.detections(msg["drone_id"], msg["frame_id"], dets))

Los frames binarios llegan ya decodificados como un dict con la cabecera más
"image" (bytes del JPEG). Los mensajes JSON llegan como dict.

Con `reconnect=True` el cliente espera a que el hub esté arriba y, si la conexión se
cae, se vuelve a conectar solo (cada `retry_delay` segundos): `recv()` y `send()` siguen
funcionando después. Los mensajes que se pierdan mientras no hay conexión no se reenvían
(son de tiempo real: el siguiente `state` o `command` los reemplaza).
"""
import asyncio
import logging

from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosed, InvalidHandshake

import protocol as P

log = logging.getLogger("hub-client")

# Errores con los que vale la pena reintentar (hub apagado, reiniciándose, red caída)
_RETRYABLE = (OSError, ConnectionClosed, InvalidHandshake, asyncio.TimeoutError)


class HubError(RuntimeError):
    pass


class HubClient:
    def __init__(self, role, url=f"ws://localhost:{P.DEFAULT_PORT}", name=None,
                 reconnect=False, retry_delay=1.0):
        if role not in P.ROLES:
            raise ValueError(f"rol desconocido {role!r}")
        self.role, self.url, self.name = role, url, name
        self.reconnect, self.retry_delay = reconnect, retry_delay
        self.client_id = None
        self.reconnects = 0             # veces que se reconectó después de la primera conexión
        self._ws = None
        self._closed = False
        self._lock = asyncio.Lock()

    async def _open(self):
        ws = await connect(self.url, max_size=P.MAX_MESSAGE_BYTES)
        try:
            await ws.send(P.encode_json(P.hello(self.role, self.name)))
            reply = P.decode_json(await asyncio.wait_for(ws.recv(), 5))
        except BaseException:
            await ws.close()
            raise
        if reply["type"] != P.WELCOME:
            await ws.close()
            raise HubError(reply.get("reason", f"respuesta inesperada: {reply}"))
        self._ws = ws
        self.client_id = reply["client_id"]

    async def connect(self):
        """Se conecta y manda el hello. Con reconnect=True espera a que el hub acepte."""
        self._closed = False
        if not self.reconnect:
            await self._open()
            return self
        await self._open_with_retry()
        return self

    async def _open_with_retry(self):
        warned = False
        while not self._closed:
            try:
                await self._open()
                if warned:
                    log.info("%s conectado de nuevo a %s", self.role, self.url)
                return
            except (*_RETRYABLE, HubError) as e:
                # HubError también se reintenta: p. ej. "ya hay un control conectado" mientras
                # el hub todavía no detecta que el control anterior se cayó.
                if not warned:
                    log.warning("%s sin conexión con %s (%s); reintentando cada %.1f s",
                                self.role, self.url, e, self.retry_delay)
                    warned = True
                await asyncio.sleep(self.retry_delay)
        raise ConnectionClosed(None, None)

    async def _reconnect(self, broken):
        """Reconecta si `broken` sigue siendo la conexión actual (varias tareas pueden
        notar la caída a la vez; solo una reconecta)."""
        async with self._lock:
            if self._ws is not broken:
                return
            self.reconnects += 1
            await self._open_with_retry()

    async def close(self):
        self._closed = True
        if self._ws is not None:
            await self._ws.close()

    async def __aenter__(self):
        return await self.connect()

    async def __aexit__(self, *exc):
        await self.close()

    # ------------------------------------------------------------ enviar

    async def send(self, msg):
        """Manda un mensaje JSON (dict). Se valida antes de enviarlo."""
        P.validate(msg)
        await self._send(P.encode_json(msg))

    async def send_frame(self, header, image_bytes):
        """Manda un frame binario. `header` viene de protocol.frame_header(...)."""
        await self._send(P.encode_frame(header, image_bytes))

    async def _send(self, data):
        ws = self._ws
        try:
            await ws.send(data)
        except ConnectionClosed:
            if not self.reconnect or self._closed:
                raise
            await self._reconnect(ws)
            await self._ws.send(data)

    # ------------------------------------------------------------ recibir

    async def recv(self, timeout=None):
        while True:
            ws = self._ws
            try:
                raw = await asyncio.wait_for(ws.recv(), timeout)
                break
            except ConnectionClosed:
                if not self.reconnect or self._closed:
                    raise
                await self._reconnect(ws)
        if isinstance(raw, bytes):
            header, image = P.decode_frame(raw)
            return {**header, "image": image}
        return P.decode_json(raw)

    def __aiter__(self):
        return self

    async def __anext__(self):
        try:
            return await self.recv()
        except ConnectionClosed:
            raise StopAsyncIteration from None
