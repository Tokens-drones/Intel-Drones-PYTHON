"""Cliente Python para el hub. Lo usan el nodo de visión, el control central y los simuladores.

Ejemplo (nodo de visión):

    async with HubClient("vision", url) as hub:
        async for msg in hub:
            if msg["type"] == "frame":
                dets = detector.detect_candidates(decodificar(msg["image"]))
                await hub.send(protocol.detections(msg["drone_id"], msg["frame_id"], dets))

Los frames binarios llegan ya decodificados como un dict con la cabecera más
"image" (bytes del JPEG). Los mensajes JSON llegan como dict.
"""
import asyncio

from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosed

import protocol as P


class HubError(RuntimeError):
    pass


class HubClient:
    def __init__(self, role, url=f"ws://localhost:{P.DEFAULT_PORT}", name=None):
        if role not in P.ROLES:
            raise ValueError(f"rol desconocido {role!r}")
        self.role, self.url, self.name = role, url, name
        self.client_id = None
        self._ws = None

    async def connect(self):
        self._ws = await connect(self.url, max_size=16 * 1024 * 1024)
        await self._ws.send(P.encode_json(P.hello(self.role, self.name)))
        reply = P.decode_json(await self._ws.recv())
        if reply["type"] != P.WELCOME:
            await self._ws.close()
            raise HubError(reply.get("reason", f"respuesta inesperada: {reply}"))
        self.client_id = reply["client_id"]
        return self

    async def close(self):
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
        await self._ws.send(P.encode_json(msg))

    async def send_frame(self, header, image_bytes):
        """Manda un frame binario. `header` viene de protocol.frame_header(...)."""
        await self._ws.send(P.encode_frame(header, image_bytes))

    # ------------------------------------------------------------ recibir

    async def recv(self, timeout=None):
        raw = await asyncio.wait_for(self._ws.recv(), timeout)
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
