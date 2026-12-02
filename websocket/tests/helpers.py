import asyncio
import contextlib

import protocol as P
from client import HubClient
from server import Hub, start


@contextlib.asynccontextmanager
async def running_hub(**kwargs):
    """Arranca un hub en un puerto libre y regresa (hub, url)."""
    hub = Hub(**kwargs)
    server = await start(hub, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    try:
        yield hub, f"ws://127.0.0.1:{port}"
    finally:
        server.close()
        await server.wait_closed()


async def connect(role, url, name=None):
    return await HubClient(role, url, name=name).connect()


async def nothing_arrives(client, wait=0.2):
    try:
        msg = await client.recv(timeout=wait)
    except asyncio.TimeoutError:
        return True
    raise AssertionError(f"no debía llegar nada y llegó {msg}")


def frame(drone_id, frame_id, payload=b"jpeg"):
    return P.frame_header(drone_id, frame_id, 640, 480, cam_pos=[drone_id, 10, 0]), payload
