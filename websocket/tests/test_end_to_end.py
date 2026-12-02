"""Los tres simuladores conectados al hub: el ciclo completo Unity -> visión -> control -> Unity."""
import asyncio
import logging

from tests.helpers import running_hub
import vision_node
from sim.fake_control import FakeControl
from sim.fake_unity import FakeUnity
from sim.fake_vision import FakeDetector


def test_full_loop_with_simulators():
    async def scenario():
        async with running_hub() as (hub, url):
            stop = asyncio.Event()
            unity = FakeUnity(n_drones=3, fps=10, state_hz=20, manual={2})
            control = FakeControl(hz=20)
            start_pos = [list(d["pos"]) for d in unity.drones]

            tasks = [asyncio.create_task(control.run(url, stop)),
                     asyncio.create_task(vision_node.run(FakeDetector(latency_ms=20, hit_rate=1.0, seed=1),
                                                         url, stop=stop))]
            await asyncio.sleep(0.2)                  # que control y visión ya estén conectados
            tasks.append(asyncio.create_task(unity.run(url, stop)))
            await asyncio.sleep(2.0)
            stop.set()
            await asyncio.gather(*tasks)
            return hub, unity, control, start_pos

    hub, unity, control, start_pos = asyncio.run(asyncio.wait_for(scenario(), 15))
    logging.getLogger().info("hub %s / unity %s", hub.stats.snapshot(), unity.summary())

    assert control.received["state"] > 10
    assert control.received["detections"] > 5 and control.best_confidence >= 0.30
    assert unity.received["command"] > 10
    assert unity.received["detections"] > 5
    assert unity.latencies_ms, "Unity debe poder medir captura -> detección"
    # drones en auto se movieron con los comandos; el manual no
    assert unity.drones[0]["pos"] != start_pos[0]
    assert unity.drones[2]["pos"] == start_pos[2]
    assert hub.stats.errors == 0
