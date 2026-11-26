import agentpy as ap
import numpy as np

from config import ControlConfig
from state import DroneState
from coverage import plan_coverage
from controller import SwarmController
from sim_physics import integrate


class DroneAgent(ap.Agent):
    """Agente de AgentPy que envuelve el estado de un dron."""
    def setup(self):
        self.state = None


class SwarmModel(ap.Model):
    def setup(self):
        self.cfg = ControlConfig()
        self.controller = SwarmController(self.cfg)
        self.agents = ap.AgentList(self, self.p.n_drones, DroneAgent)
        self.history = []

        plans = plan_coverage(self.p.n_drones, self.p.width, self.p.depth, self.cfg)
        for i, agent in enumerate(self.agents):
            start = plans[i][0].copy()
            start[2] = 0.0
            agent.state = DroneState(id=i, pos=start, waypoints=plans[i])

    def step(self):
        states = [a.state for a in self.agents]

        for s in states:
            others = [o for o in states if o is not s]
            cmd = self.controller.command(s, others)
            if cmd is not None:
                s.vel = cmd

        integrate(states, self.cfg.dt)   # SOLO simulación offline
        self.history.append(np.array([s.pos for s in states]))