import numpy as np
import matplotlib.pyplot as plt
from swarm_model import SwarmModel

TARGET = [45, 0, 30]


def main():
    params = {
        "n_drones": 3, "width": 90, "depth": 60,
        # max_conf 0.95 = persona real; prueba con 0.5 para un señuelo
        "targets": [{"pos": TARGET, "max_conf": 0.95}],
    }
    model = SwarmModel(params)
    model.run(steps=1500, display=False)

    hist = np.array(model.history)            # (pasos, drones, 3)
    modes = model.mode_history
    n = hist.shape[1]

    min_dist = min(
        np.linalg.norm(hist[:, i] - hist[:, j], axis=1).min()
        for i in range(n) for j in range(i + 1, n)
    )
    t_all = next((k for k, m in enumerate(modes) if all(x == "CONVERGE" for x in m)), None)
    print(f"Distancia mínima entre drones: {min_dist:.2f} m")
    print(f"Modos finales: {modes[-1]}")
    for kind in ("TARGET_CONFIRMED", "TARGET_REJECTED"):
        sent = [m for m in model.bus.log if m.kind == kind]
        print(f"Mensajes {kind}: {len(sent)} (enviados por drones {sorted({m.sender for m in sent})})")
    print("Todos convergieron en: " + (f"{t_all * model.cfg.dt:.1f} s" if t_all is not None else "nunca"))

    for i in range(n):
        plt.plot(hist[:, i, 0], hist[:, i, 2], label=f"dron {i}")
    plt.scatter([TARGET[0]], [TARGET[2]], marker="*", s=250, c="red", zorder=5, label="objetivo")
    plt.xlabel("x (m)"); plt.ylabel("z (m)")
    plt.title("Trayectorias vistas desde arriba")
    plt.legend(); plt.axis("equal")
    plt.show()


if __name__ == "__main__":
    main()