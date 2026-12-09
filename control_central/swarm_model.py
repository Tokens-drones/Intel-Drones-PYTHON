import agentpy as ap
import numpy as np

from control_config import ControlConfig
from state import DroneState
from coverage import plan_coverage
from controller import SwarmController
from navigator import Navigator
from obstacles import boxes_from_dicts
from verification import VerificationPolicy
from coverage_report import coverage_gaps
from fake_vision import FakeVision, FakeTarget
from messages import MessageBus
from drone_agent import DroneAgent
from sim_physics import integrate


class SwarmModel(ap.Model):
    """Parámetros: n_drones, width, depth y opcionales origin=(x, z), polygon=[(x, z), ...] (terreno no rectangular), targets, manual_ids,
    obstacles (lista de {"center", "size"}: los drones los rodean con A* 3D).
    live=True: las posiciones las entrega Unity (no hay física propia ni historial);
    el ciclo de los agentes se ejecuta con run_agents()."""

    def build_vision(self):
        """Visión simulada a partir de los parámetros. En vivo se sustituye por HubVision."""
        targets = [FakeTarget(np.array(t["pos"], dtype=float), t.get("max_conf", 0.95))
                   for t in self.p.get("targets", [])]
        return FakeVision(targets) if targets else None

    def setup(self):
        self.cfg = ControlConfig()
        boxes = boxes_from_dicts(self.p.get("obstacles", []))
        self.navigator = Navigator(self.cfg, boxes) if boxes else None
        self.controller = SwarmController(self.cfg, self.navigator)
        self.policy = VerificationPolicy(self.cfg)
        self.bus = MessageBus()
        self.vision = self.build_vision()
        self.history, self.mode_history = [], []
        self.now = 0.0          # segundos; offline avanza cfg.dt por paso, en vivo lo fija el adaptador

        origin = tuple(self.p.get("origin", (0.0, 0.0)))
        self.agents = ap.AgentList(self, self.p.n_drones, DroneAgent)
        polygon = self.p.get("polygon")
        plans = plan_coverage(self.p.n_drones, self.p.width, self.p.depth, self.cfg, origin, polygon)
        manual = set(self.p.get("manual_ids", []))
        for i, agent in enumerate(self.agents):
            start = plans[i][0].copy()
            if polygon is None:
                start[2] = origin[1]
            agent.state = DroneState(id=i, pos=start, waypoints=plans[i],
                                     mode="MANUAL" if i in manual else "SEARCH")

    def run_agents(self):
        """Un ciclo completo de los agentes: llegan mensajes, perciben, deciden y actúan."""
        self.bus.deliver([a.state.id for a in self.agents])   # mensajes del tick anterior
        self.agents.perceive()
        self.agents.decide_mode()
        self.agents.decide_motion()
        self.agents.act()

    def coverage_gaps(self):
        """Waypoints de SEARCH saltados por inalcanzables, por dron (ver coverage_report)."""
        return coverage_gaps([a.state for a in self.agents])

    def step(self):
        self.run_agents()
        if self.p.get("live", False):
            return
        states = [a.state for a in self.agents]
        integrate(states, self.cfg.dt)           # SOLO simulación offline
        self.now += self.cfg.dt
        self.history.append(np.array([s.pos for s in states]))
        self.mode_history.append([s.mode for s in states])