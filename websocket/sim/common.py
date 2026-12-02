"""Utilidades compartidas por los simuladores."""
import asyncio


async def run_until_stop(stop, coros, logger):
    """Corre las corrutinas hasta que `stop` se active o una de ellas falle
    (por ejemplo, si el hub se cae). Lo usan los tres simuladores."""
    tasks = [asyncio.create_task(c) for c in coros]
    stopper = asyncio.create_task(stop.wait())
    done, _ = await asyncio.wait([stopper, *tasks], return_when=asyncio.FIRST_COMPLETED)
    for t in [stopper, *tasks]:
        t.cancel()
    await asyncio.gather(stopper, *tasks, return_exceptions=True)
    for t in done:
        if t is not stopper and not t.cancelled() and t.exception() is not None:
            logger.error("se detuvo por un error: %r", t.exception())
            raise t.exception()

