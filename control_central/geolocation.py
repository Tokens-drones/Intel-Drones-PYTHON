"""Geometría de cámara: de una caja 2D del detector a un punto 3D en el suelo.

Convenciones de Unity: mano izquierda, Y arriba, cámara mirando hacia +Z local, +X a la
derecha, +Y arriba. La rotación es un cuaternión [x, y, z, w]. El píxel (0, 0) es la
esquina superior izquierda de la imagen y v crece hacia abajo. `fov` es el campo de
visión VERTICAL en grados (Camera.fieldOfView).
"""
import math

import numpy as np


def rotate(q, v):
    """Rota el vector v con el cuaternión q = [x, y, z, w]."""
    x, y, z, w = (float(c) for c in q)
    n = math.sqrt(x * x + y * y + z * z + w * w)
    if n == 0:
        raise ValueError("cuaternión nulo")
    u = np.array([x, y, z]) / n
    w = w / n
    t = 2.0 * np.cross(u, v)
    return np.asarray(v, dtype=float) + w * t + np.cross(u, t)


def conjugate(q):
    x, y, z, w = q
    return [-x, -y, -z, w]


def focal_px(height, fov_deg):
    return (height / 2.0) / math.tan(math.radians(fov_deg) / 2.0)


def pixel_ray(u, v, width, height, fov_deg, cam_rot):
    """Dirección (unitaria, en el mundo) del rayo que sale de la cámara por el píxel (u, v)."""
    f = focal_px(height, fov_deg)
    local = np.array([(u - width / 2.0) / f, -(v - height / 2.0) / f, 1.0])
    return rotate(cam_rot, local / np.linalg.norm(local))


def intersect_plane(ray, cam_pos, plane_y=0.0, max_distance=200.0):
    """Punto donde el rayo corta el plano horizontal y = plane_y, o None si no lo corta
    (mira hacia arriba o al horizonte, la cámara está debajo del plano, o queda muy lejos)."""
    dy = ray[1]
    if dy >= -1e-9:
        return None
    t = (plane_y - cam_pos[1]) / dy
    if t <= 0 or t > max_distance:
        return None
    return np.asarray(cam_pos, dtype=float) + t * ray


def world_to_pixel(point, cam_pos, cam_rot, fov_deg, width, height):
    """Inversa de pixel_ray: dónde cae un punto del mundo en la imagen, o None si queda
    detrás de la cámara. Sirve para simular detecciones y para probar la geometría."""
    local = rotate(conjugate(cam_rot), np.asarray(point, dtype=float) - np.asarray(cam_pos, dtype=float))
    if local[2] <= 1e-9:
        return None
    f = focal_px(height, fov_deg)
    return width / 2.0 + f * local[0] / local[2], height / 2.0 - f * local[1] / local[2]


def locate_bbox(bbox, frame, image_size=None, plane_y=0.0, anchor="center", max_distance=200.0):
    """Posición 3D (en el plano y = plane_y) del objeto dentro de la caja [x1, y1, x2, y2].

    `frame` es la cabecera del frame que acompaña a las detecciones: cam_pos, cam_rot, fov
    y (width, height). Si falta algo, devuelve None: sin la pose de la cámara no se puede
    ubicar el objetivo.
    anchor="center": centro de la caja (cámaras que miran hacia abajo).
    anchor="bottom": centro del borde inferior, o sea los pies (cámaras oblicuas)."""
    if not isinstance(frame, dict):
        return None
    try:
        cam_pos = np.array(frame["cam_pos"], dtype=float)
        cam_rot = [float(c) for c in frame["cam_rot"]]
        fov = float(frame["fov"])
        width = frame.get("width") or (image_size[0] if image_size else None)
        height = frame.get("height") or (image_size[1] if image_size else None)
        x1, y1, x2, y2 = (float(c) for c in bbox)
        if cam_pos.shape != (3,) or len(cam_rot) != 4 or not (0 < fov < 180) or not width or not height:
            return None
        u = (x1 + x2) / 2.0
        v = (y1 + y2) / 2.0 if anchor == "center" else y2
        ray = pixel_ray(u, v, width, height, fov, cam_rot)
    except (KeyError, TypeError, ValueError, IndexError):
        return None
    return intersect_plane(ray, cam_pos, plane_y, max_distance)