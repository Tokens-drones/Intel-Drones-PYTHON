import math

import numpy as np
import pytest

from geolocation import intersect_plane, locate_bbox, pixel_ray, world_to_pixel

W, H, FOV = 640, 480, 60.0
DOWN = [0.7071068, 0.0, 0.0, 0.7071068]          # la que usa el Unity falso: mira hacia abajo


def q_axis(axis, deg):
    s, c = math.sin(math.radians(deg) / 2), math.cos(math.radians(deg) / 2)
    v = {"x": (s, 0, 0), "y": (0, s, 0), "z": (0, 0, s)}[axis]
    return [*v, c]


def q_mul(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return [aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz]


def euler(x, y, z=0.0):
    """Quaternion.Euler de Unity: primero Z, luego X, luego Y."""
    return q_mul(q_mul(q_axis("y", y), q_axis("x", x)), q_axis("z", z))


def frame(cam_pos, cam_rot, **extra):
    return {"cam_pos": list(cam_pos), "cam_rot": list(cam_rot), "fov": FOV, "width": W, "height": H, **extra}


def box_at(u, v, half=5):
    return [u - half, v - half, u + half, v + half]


def test_straight_down_center_pixel_is_right_below_the_camera():
    p = locate_bbox(box_at(320, 240), frame((5, 10, 7), DOWN))
    assert np.allclose(p, (5, 0, 7), atol=1e-2)


def test_with_the_unity_camera_image_up_is_plus_z_and_image_right_is_plus_x():
    f = (H / 2) / math.tan(math.radians(FOV / 2))
    top = locate_bbox(box_at(320, 0), frame((5, 10, 7), DOWN))
    right = locate_bbox(box_at(640, 240), frame((5, 10, 7), DOWN))
    assert top[2] == pytest.approx(7 + 10 * (H / 2) / f, abs=1e-2) and top[0] == pytest.approx(5, abs=1e-2)
    assert right[0] == pytest.approx(5 + 10 * (W / 2) / f, abs=1e-2) and right[2] == pytest.approx(7, abs=1e-2)


def test_pitched_camera_looking_along_plus_z():
    p = locate_bbox(box_at(320, 240), frame((0, 10, 0), euler(45, 0)))
    assert np.allclose(p, (0, 0, 10), atol=1e-6)            # a 45°, llega a tanta distancia como altura


def test_yaw_90_looks_toward_plus_x():
    p = locate_bbox(box_at(320, 240), frame((0, 10, 0), euler(45, 90)))
    assert np.allclose(p, (10, 0, 0), atol=1e-6)


def test_horizon_and_upward_cameras_do_not_hit_the_ground():
    assert locate_bbox(box_at(320, 240), frame((0, 10, 0), euler(0, 0))) is None
    assert locate_bbox(box_at(320, 240), frame((0, 10, 0), euler(-30, 0))) is None


def test_rays_that_land_too_far_are_discarded():
    assert locate_bbox(box_at(320, 240), frame((0, 10, 0), euler(2, 0))) is None      # ~286 m
    assert locate_bbox(box_at(320, 240), frame((0, 10, 0), euler(3, 0))) is not None  # ~190 m


def test_camera_below_the_plane_cannot_see_it():
    assert locate_bbox(box_at(320, 240), frame((0, -1, 0), DOWN)) is None


def test_bottom_anchor_is_closer_than_center_on_an_oblique_camera():
    fr = frame((0, 10, 0), euler(45, 0))
    box = [300, 200, 340, 300]
    center = locate_bbox(box, fr, anchor="center")
    bottom = locate_bbox(box, fr, anchor="bottom")
    assert bottom[2] < center[2]


@pytest.mark.parametrize("rot", [DOWN, euler(45, 0), euler(60, 135), euler(70, -40, 10)])
def test_round_trip_world_to_pixel_and_back(rot):
    rng = np.random.default_rng(1)
    cam = (3.0, 12.0, -4.0)
    ok = 0
    for _ in range(200):
        target = np.array([rng.uniform(-8, 8), 0.0, rng.uniform(-8, 8)]) + np.array([cam[0], 0, cam[2]])
        px = world_to_pixel(target, cam, rot, FOV, W, H)
        if px is None or not (0 <= px[0] <= W and 0 <= px[1] <= H):
            continue
        back = locate_bbox(box_at(*px), frame(cam, rot))
        assert back is not None and np.allclose(back, target, atol=1e-6)
        ok += 1
    assert ok > 20                                           # la prueba sí ejercitó casos


def test_missing_or_invalid_pose_returns_none():
    good = frame((0, 10, 0), DOWN)
    assert locate_bbox(box_at(320, 240), None) is None
    for key in ("cam_pos", "cam_rot", "fov"):
        bad = {k: v for k, v in good.items() if k != key}
        assert locate_bbox(box_at(320, 240), bad) is None
    assert locate_bbox(box_at(320, 240), {**good, "fov": 0}) is None
    assert locate_bbox(box_at(320, 240), {**good, "cam_rot": [0, 0, 0, 0]}) is None
    assert locate_bbox(box_at(320, 240), {**good, "cam_pos": [1, 2]}) is None


def test_image_size_from_the_message_is_used_when_the_frame_has_none():
    fr = frame((0, 10, 0), DOWN)
    del fr["width"], fr["height"]
    assert locate_bbox(box_at(320, 240), fr) is None
    assert locate_bbox(box_at(320, 240), fr, image_size=[W, H]) is not None


def test_pixel_ray_is_unit_length():
    assert np.linalg.norm(pixel_ray(10, 20, W, H, FOV, euler(30, 40))) == pytest.approx(1.0)


def test_intersect_plane_at_another_height():
    p = intersect_plane(np.array([0.0, -1.0, 0.0]), np.array([1.0, 10.0, 2.0]), plane_y=0.9)
    assert np.allclose(p, (1.0, 0.9, 2.0))