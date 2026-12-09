import logging
import time

import numpy as np

from hub_vision import HubVision
from messages import TARGET_CONFIRMED
from swarm_model import SwarmModel

log = logging.getLogger("control.adapter")


class ControlAdapter:
    """Une el mundo real (mensajes del hub) con los agentes. No sabe de red:
    recibe diccionarios y devuelve órdenes, así se prueba sin WebSocket.

    - Los ids de Unity pueden ser cualquiera; internamente los drones son 0..n-1.
    - El modelo se crea con el primer "state" (ahí se sabe cuántos drones hay).
    - Unity manda "manual"/"auto"; los agentes usan MANUAL/SEARCH/VERIFY/CONVERGE.
    - Sin "state" nuevo por más de state_timeout_s: una orden de velocidad cero (una vez)
      y silencio hasta que vuelva.
    """

    def __init__(self, width=90.0, depth=60.0, origin=(0.0, 0.0), state_timeout_s=1.0,
                clock=time.monotonic, vision=None, obstacles=None, polygon=None):
        self.width, self.depth, self.origin = width, depth, tuple(origin)
        self.obstacles = list(obstacles or [])
        self.polygon = [tuple(p) for p in polygon] if polygon else None
        self.state_timeout_s, self.clock = state_timeout_s, clock
        self.vision = vision if vision is not None else HubVision(clock=clock)
        self.model = None
        self.unity_ids = []                   # índice -> id de Unity
        self.index = {}                       # id de Unity -> índice
        self.last_state_at = None
        self._held = False
        self._warned = set()

    # ------------------------------------------------------------ entrada

    def _build(self, ids):
        self.unity_ids = sorted(ids)
        self.index = {uid: i for i, uid in enumerate(self.unity_ids)}
        self.model = SwarmModel({"n_drones": len(ids), "width": self.width, "depth": self.depth,
                            "origin": self.origin, "live": True,
                            "obstacles": self.obstacles, "polygon": self.polygon})
        self.model.sim_setup()
        self.model.vision = self.vision
        log.info("modelo creado con %d drones (ids de Unity %s)", len(ids), self.unity_ids)
        log.info("área de búsqueda: %s", self.describe_area())

    def describe_area(self):
        """Texto para el log: qué terreno se está recorriendo (polígono o rectángulo)."""
        if self.polygon:
            xs, zs = [p[0] for p in self.polygon], [p[1] for p in self.polygon]
            return (f"polígono de {len(self.polygon)} puntos, x {min(xs):.1f}..{max(xs):.1f} m, "
                    f"z {min(zs):.1f}..{max(zs):.1f} m")
        return (f"rectángulo {self.width:g} x {self.depth:g} m desde x={self.origin[0]:g}, "
                f"z={self.origin[1]:g}")

    def _warn_once(self, key, text, *args):
        if key not in self._warned:
            self._warned.add(key)
            log.warning(text, *args)

    def _last_confirmed_target(self):
        for m in reversed(self.model.bus.log):
            if m.kind == TARGET_CONFIRMED:
                return m.pos
        return None

    def _apply_unity_mode(self, st, unity_mode):
        if unity_mode == "manual":
            st.mode = "MANUAL"
        elif st.mode == "MANUAL":
            # Vuelve a auto: retoma su waypoint pendiente, o se une a la convergencia si
            # el objetivo ya se confirmó mientras estaba en manual.
            st.confirm_count = 0
            st.verify_age = st.verify_total = 0.0
            st.verify_t = None
            target = self._last_confirmed_target()
            if target is not None:
                st.mode, st.target_pos = "CONVERGE", np.array(target, dtype=float)
            else:
                st.mode, st.target_pos = "SEARCH", None

    def on_state(self, msg):
        drones = msg["drones"]
        if self.model is None:
            if not drones:
                return
            self._build([d["id"] for d in drones])
        self.last_state_at = self.clock()
        self._held = False
        for d in drones:
            i = self.index.get(d["id"])
            if i is None:
                self._warn_once(("id", d["id"]), "dron %s no estaba en el primer state; se ignora", d["id"])
                continue
            st = self.model.agents[i].state
            st.pos = np.array(d["pos"], dtype=float)
            st.vel = np.array(d.get("vel", (0.0, 0.0, 0.0)), dtype=float)
            self._apply_unity_mode(st, d.get("mode", "auto"))

    def on_detections(self, msg):
        if self.model is None:
            return
        i = self.index.get(msg["drone_id"])
        if i is None:
            return
        self.vision.push(i, msg)

    # ------------------------------------------------------------ salida

    def _commands(self, hold=False):
        out = []
        for i, agent in enumerate(self.model.agents):
            if agent.state.mode == "MANUAL":
                continue                                    # en manual manda el joystick
            v = np.zeros(3) if hold or agent.cmd is None else agent.cmd
            out.append({"id": self.unity_ids[i], "velocity": [round(float(x), 3) for x in v]})
        return out

    def tick(self):
        """Un ciclo de control. Devuelve la lista de órdenes [{"id", "velocity"}] o None."""
        if self.model is None:
            return None
        if self.clock() - self.last_state_at > self.state_timeout_s:
            if self._held:
                return None
            self._held = True
            log.warning("Unity dejó de mandar state: se detienen los drones")
            return self._commands(hold=True) or None
        self.model.now = self.clock()
        self.model.run_agents()
        return self._commands() or None

    def modes(self):
        """Modo de cada dron por id de Unity (para logs y pruebas)."""
        if self.model is None:
            return {}
        return {self.unity_ids[i]: a.state.mode for i, a in enumerate(self.model.agents)}

    def coverage_gaps(self):
        """Waypoints de SEARCH que se saltaron por inalcanzables, por id de Unity."""
        if self.model is None:
            return {}
        return {self.unity_ids[i]: g for i, g in self.model.coverage_gaps().items()}
