"""Pruebas con red real: el hub de websocket/, el Unity falso y el nodo de control."""
import asyncio
import gc
import socket

import control_node                         # agrega ../websocket al path (protocol, client, server, sim)
from server import Hub, start
from sim.fake_unity import FakeUnity


def run(coro, timeout=40):
    return asyncio.run(asyncio.wait_for(coro, timeout))


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def has_control(hub):
    return any(c.role == "control" for c in hub.clients.values())


async def wait_for(condition, seconds):
    for _ in range(int(seconds * 20)):
        if condition():
            return True
        await asyncio.sleep(0.05)
    return False


def test_control_node_drives_the_fake_unity_through_the_hub():
    async def scenario():
        hub = Hub()
        server = await start(hub, "127.0.0.1", 0)
        url = f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}"
        stop = asyncio.Event()
        unity = FakeUnity(n_drones=3, fps=2)
        start_pos = [list(d["pos"]) for d in unity.drones]
        node = asyncio.create_task(control_node.run(url, stop=stop, width=90, depth=60))
        await asyncio.sleep(0.3)
        tasks = [node, asyncio.create_task(unity.run(url, stop))]
        await asyncio.sleep(4)
        connected = has_control(hub)
        stop.set()
        await asyncio.gather(*tasks)
        server.close()
        await server.wait_closed()
        return hub, unity, start_pos, connected

    hub, unity, start_pos, connected = run(scenario())
    assert connected
    assert hub.stats.errors == 0
    assert unity.received["command"] > 20                              # ~10 Hz durante ~4 s
    for d, p0 in zip(unity.drones, start_pos):
        assert sum(abs(a - b) for a, b in zip(d["pos"], p0)) > 3.0     # los tres drones se movieron
    assert all(abs(c) <= 3.0 + 1e-6 for d in unity.drones for c in d["vel"])   # sin pasar la velocidad máxima


def test_control_node_waits_for_the_hub_and_reconnects_after_it_drops():
    async def scenario():
        port = free_port()
        url = f"ws://127.0.0.1:{port}"
        stop = asyncio.Event()
        node = asyncio.create_task(control_node.run(url, stop=stop, retry_delay=0.2))

        await asyncio.sleep(1.0)                                       # el hub todavía no existe
        hub1 = Hub()
        server1 = await start(hub1, "127.0.0.1", port)
        first = await wait_for(lambda: has_control(hub1), 6)

        server1.close()                                                # el hub se cae
        await server1.wait_closed()
        await asyncio.sleep(0.5)
        hub2 = Hub()
        server2 = await start(hub2, "127.0.0.1", port)
        second = await wait_for(lambda: has_control(hub2), 6)

        stop.set()
        await asyncio.wait_for(node, 10)                               # termina limpio
        server2.close()
        await server2.wait_closed()
        return first, second

    first, second = run(scenario())
    assert first, "no conectó cuando el hub apareció después"
    assert second, "no reconectó cuando el hub volvió"


def test_a_second_control_node_waits_until_the_first_one_leaves():
    async def scenario():
        hub = Hub()
        server = await start(hub, "127.0.0.1", 0)
        url = f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}"
        stop_a, stop_b = asyncio.Event(), asyncio.Event()
        node_a = asyncio.create_task(control_node.run(url, stop=stop_a, retry_delay=0.2))
        assert await wait_for(lambda: has_control(hub), 6)
        node_b = asyncio.create_task(control_node.run(url, stop=stop_b, retry_delay=0.2))
        await asyncio.sleep(1.0)
        only_one = sum(c.role == "control" for c in hub.clients.values())   # el segundo no entra
        stop_a.set()
        await asyncio.wait_for(node_a, 10)
        b_took_over = await wait_for(lambda: has_control(hub), 6)           # ahora sí
        stop_b.set()
        await asyncio.wait_for(node_b, 10)
        server.close()
        await server.wait_closed()
        return only_one, b_took_over

    only_one, b_took_over = run(scenario())
    assert only_one == 1
    assert b_took_over


def test_stop_ends_the_node_even_if_the_hub_never_shows_up():
    async def scenario():
        stop = asyncio.Event()
        node = asyncio.create_task(control_node.run(f"ws://127.0.0.1:{free_port()}", stop=stop, retry_delay=0.2))
        await asyncio.sleep(0.8)
        stop.set()
        await asyncio.wait_for(node, 5)

    run(scenario())


def test_cancelling_the_node_leaves_no_orphan_tasks():
    """Ctrl+C cancela la tarea principal; las tareas internas no deben quedar con una excepción
    sin recoger (asyncio la reporta como "Task exception was never retrieved")."""
    async def scenario():
        reported = []
        asyncio.get_running_loop().set_exception_handler(lambda loop, ctx: reported.append(ctx.get("message")))
        hub = Hub()
        server = await start(hub, "127.0.0.1", 0)
        url = f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}"
        node = asyncio.create_task(control_node.run(url, retry_delay=0.2))
        assert await wait_for(lambda: has_control(hub), 6)
        node.cancel()
        await asyncio.gather(node, return_exceptions=True)
        await asyncio.sleep(0.3)
        gc.collect()                                    # aquí es cuando asyncio reporta las tareas huérfanas
        await asyncio.sleep(0.1)
        server.close()
        await server.wait_closed()
        return reported

    assert run(scenario()) == []
