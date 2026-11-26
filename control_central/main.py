import numpy as np
import matplotlib.pyplot as plt
from swarm_model import SwarmModel


def main():
    params = {"n_drones": 3, "width": 90, "depth": 60}
    model = SwarmModel(params)
    model.run(steps=1500, display=False)

    hist = np.array(model.history)          # (pasos, drones, 3)

    # distancia mínima entre drones durante toda la simulación
    n = hist.shape[1]
    min_dist = min(
        np.linalg.norm(hist[:, i] - hist[:, j], axis=1).min()
        for i in range(n) for j in range(i + 1, n)
    )
    print(f"Distancia mínima entre drones: {min_dist:.2f} m")

    for i in range(n):
        plt.plot(hist[:, i, 0], hist[:, i, 2], label=f"dron {i}")
    plt.xlabel("x (m)")
    plt.ylabel("z (m)")
    plt.title("Trayectorias vistas desde arriba")
    plt.legend()
    plt.axis("equal")
    plt.show()


if __name__ == "__main__":
    main()