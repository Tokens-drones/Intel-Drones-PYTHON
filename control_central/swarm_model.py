import agentpy as ap
import numpy as np

from config import ControlConfig
from state import DroneState
from coverage import plan_coverage
from fake_vision import FakeVision, FakeTarget
from swarm_runner import SwarmRunner


class DroneAgent(ap.Agent):
    def setup(self):
        self.state = None


class SwarmModel(ap.Model):
    def setup(self):
        self.cfg = ControlConfig()
        self.agents = ap.AgentList(self, self.p.n_drones, DroneAgent)
        self.history, self.mode_history = [], []

        targets = [FakeTarget(np.array(t["pos"], dtype=float), t.get("max_conf", 0.95))
                   for t in self.p.get("targets", [])]
        vision = FakeVision(targets) if targets else None
        self.runner = SwarmRunner(self.cfg, vision)

        plans = plan_coverage(self.p.n_drones, self.p.width, self.p.depth, self.cfg)
        for i, agent in enumerate(self.agents):
            start = plans[i][0].copy()
            start[2] = 0.0
            agent.state = DroneState(id=i, pos=start, waypoints=plans[i])

    def step(self):
        states = [a.state for a in self.agents]
        self.runner.tick(states)
        self.history.append(np.array([s.pos for s in states]))
        self.mode_history.append([s.mode for s in states])