from collections import defaultdict
from dataclasses import dataclass
import numpy as np

TARGET_CONFIRMED = "TARGET_CONFIRMED"   # "encontré al objetivo, vengan"
TARGET_REJECTED = "TARGET_REJECTED"     # "revisé este lugar y no hay nada"


@dataclass
class Message:
    kind: str
    sender: int
    pos: np.ndarray


class MessageBus:
    """Canal de comunicación entre agentes.
    Un mensaje enviado en el tick t se entrega al inicio del tick t+1."""
    def __init__(self):
        self._pending = []
        self._inbox = defaultdict(list)
        self.log = []                      # historial completo (para métricas y la presentación)

    def broadcast(self, msg):
        self._pending.append(msg)
        self.log.append(msg)

    def deliver(self, agent_ids):
        for msg in self._pending:
            for aid in agent_ids:
                if aid != msg.sender:
                    self._inbox[aid].append(msg)
        self._pending.clear()

    def collect(self, agent_id):
        return self._inbox.pop(agent_id, [])