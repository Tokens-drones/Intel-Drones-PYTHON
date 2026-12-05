"""Mundo simulado para probar el adaptador sin red: Unity (movimiento, cámaras que miran hacia
abajo) y visión (detecciones con el mismo formato que arma el hub, incluida la pose del frame)."""
import numpy as np

from geolocation import focal_px, world_to_pixel

W, H, FOV = 640, 480, 60.0
DOWN = [0.7071068, 0.0, 0.0, 0.7071068]


class WorldSim:
    def __init__(self, unity_ids, starts, target=None, max_conf=0.95, detect_range=40.0,
                 noise_px=0.0, dt=0.1, seed=0):
        self.dt, self.target, self.max_conf, self.range = dt, target, max_conf, detect_range
        self.noise_px, self.rng = noise_px, np.random.default_rng(seed)
        self.drones = {uid: {"pos": np.array(p, dtype=float), "vel": np.zeros(3), "mode": "auto"}
                       for uid, p in zip(unity_ids, starts)}
        self.t, self.frame_id = 0.0, 0
        self.commanded = []                              # (paso, id) de cada orden recibida

    def state_msg(self):
        return {"type": "state", "t": round(self.t, 3),
                "drones": [{"id": uid, "pos": d["pos"].tolist(), "vel": d["vel"].tolist(), "mode": d["mode"]}
                           for uid, d in self.drones.items()]}

    def detection_msgs(self):
        out = []
        for uid, d in self.drones.items():
            self.frame_id += 1
            header = {"drone_id": uid, "frame_id": self.frame_id, "width": W, "height": H,
                      "cam_pos": d["pos"].tolist(), "cam_rot": DOWN, "fov": FOV}
            dets = []
            if self.target is not None:
                conf = self.max_conf * (1 - np.linalg.norm(d["pos"] - self.target) / self.range)
                px = world_to_pixel(self.target, d["pos"], DOWN, FOV, W, H)
                if px is not None and conf >= 0.30:
                    u, v = px[0] + self.rng.normal(0, self.noise_px), px[1] + self.rng.normal(0, self.noise_px)
                    half = focal_px(H, FOV) * 0.5 / max(d["pos"][1] - self.target[1], 0.5)   # persona de ~1 m
                    if 0 <= u <= W and 0 <= v <= H:
                        dets.append({"class": "person", "confidence": round(float(conf), 3),
                                     "bounding_box": [u - half, v - half, u + half, v + half]})
            out.append({"type": "detections", "drone_id": uid, "frame_id": self.frame_id,
                        "image_size": [W, H], "detections": dets, "frame": header})
        return out

    def apply(self, commands, step):
        for c in commands or []:
            d = self.drones[c["id"]]
            self.commanded.append((step, c["id"]))
            if d["mode"] == "auto":                      # en manual manda el joystick
                d["vel"] = np.array(c["velocity"], dtype=float)

    def step(self):
        for d in self.drones.values():
            d["pos"] = d["pos"] + d["vel"] * self.dt
        self.t += self.dt