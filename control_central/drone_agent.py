import agentpy as ap
import numpy as np

from messages import Message, TARGET_CONFIRMED, TARGET_REJECTED
from convergence import apply_message
from rejected import RejectedZones
from verification import CONFIRMED, DISCARDED


class DroneAgent(ap.Agent):
    """Un dron como agente: percibe, decide su modo, decide su movimiento y actúa.
    La lógica de cada decisión vive en piezas puras (verification, goals, controller);
    el agente las usa y se comunica con los demás por el bus de mensajes."""

    def setup(self):
        self.state = None                                   # DroneState (lo asigna el modelo)
        self.zones = RejectedZones(self.model.cfg.reject_radius)   # memoria PROPIA
        self.detection = None
        self.estimate = None
        self.fresh = False                                  # ¿llegó información nueva de la cámara?
        self.last_fresh = 0.0                               # instante del último dato de la cámara
        self.cmd = None

    # 1. PERCIBIR: mensajes de otros agentes + cámara
    def perceive(self):
        for msg in self.model.bus.collect(self.state.id):
            apply_message(self.state, self.zones, msg)

        self.detection, self.estimate, self.fresh = None, None, False
        if self.model.vision is None or self.state.mode not in ("SEARCH", "VERIFY"):
            return
        obs = self.model.vision.observe(self.state)
        if obs is None:                                     # no llegó nada nuevo
            return
        det, est = obs
        if det is not None and est is not None and self.zones.contains(est):
            det = None                                      # ya sé que ahí no hay nada
        self.detection, self.estimate, self.fresh = det, est, True

    # 2. DECIDIR EL MODO: ¿sigo buscando, verifico, confirmo o descarto?
    def decide_mode(self):
        s = self.state
        if self.model.vision is None:
            return
        
        now = self.model.now
        
        if self.fresh:
            self.last_fresh = now
        elif s.mode == "VERIFY":
            # Sin datos nuevos no hay nada que decidir... salvo que la visión lleve mucho sin
            # responder: entonces cuenta como "no vi nada" y el timeout de VERIFY sigue corriendo.
            if now - self.last_fresh < self.model.cfg.vision_stale_s:
                return
        else:
            self.last_fresh = now
            return
        
        before = None if s.target_pos is None else s.target_pos.copy()
        event = self.model.policy.update(s, self.detection, now)
        
        # sin posición 3D (estimate None) el dron no puede ir al objetivo
        if self.detection is not None and self.estimate is not None and s.mode in ("VERIFY", "CONVERGE"):
            s.target_pos = np.array(self.estimate, dtype=float)

        # COMUNICAR lo que decidí
        if event == CONFIRMED and s.target_pos is not None:
            self.model.bus.broadcast(Message(TARGET_CONFIRMED, s.id, s.target_pos.copy()))
        elif event == DISCARDED and before is not None:
            self.zones.add(before)
            self.model.bus.broadcast(Message(TARGET_REJECTED, s.id, before))

    # 3. DECIDIR EL MOVIMIENTO: a dónde voy y con qué velocidad
    def decide_motion(self):
        others = [a.state for a in self.model.agents if a is not self]
        self.cmd = self.model.controller.command(self.state, others)

    # 4. ACTUAR: publicar mi orden (None si estoy en MANUAL)
    def act(self):
        if self.cmd is not None:
            self.state.vel = self.cmd