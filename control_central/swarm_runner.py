from controller import SwarmController
from verification import VerificationPolicy
from convergence import share_confirmed_target
from sim_physics import integrate


class SwarmRunner:
    """Un tick completo: visión -> verificación -> convergencia -> órdenes -> física."""
    def __init__(self, cfg, vision=None):
        self.cfg = cfg
        self.vision = vision
        self.controller = SwarmController(cfg)
        self.policy = VerificationPolicy(cfg)

    def tick(self, states):
        if self.vision is not None:
            for s in states:
                if s.mode in ("SEARCH", "VERIFY"):
                    det, est = self.vision.observe(s)
                    self.policy.update(s, det)
                    if det is not None and s.mode in ("VERIFY", "CONVERGE"):
                        s.target_pos = est.copy()

        share_confirmed_target(states)

        for s in states:
            others = [o for o in states if o is not s]
            cmd = self.controller.command(s, others)
            if cmd is not None:
                s.vel = cmd

        integrate(states, self.cfg.dt)   # SOLO simulación offline