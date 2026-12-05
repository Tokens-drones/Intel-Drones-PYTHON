import numpy as np

from state import DroneState
from hub_vision import HubVision
from geolocation import world_to_pixel

W, H, FOV = 640, 480, 60.0
DOWN = [0.7071068, 0.0, 0.0, 0.7071068]
CAM = (10.0, 10.0, 20.0)


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def message(target=(10.0, 0.0, 20.0), conf=0.8, with_frame=True, empty=False):
    u, v = world_to_pixel(target, CAM, DOWN, FOV, W, H)
    msg = {"type": "detections", "drone_id": 7, "frame_id": 1, "image_size": [W, H],
           "detections": [] if empty else [{"class": "person", "confidence": conf,
                                            "bounding_box": [u - 20, v - 20, u + 20, v + 20]}]}
    if with_frame:
        msg["frame"] = {"drone_id": 7, "frame_id": 1, "width": W, "height": H,
                        "cam_pos": list(CAM), "cam_rot": DOWN, "fov": FOV}
    return msg


def test_detection_is_located_and_delivered_once():
    vision = HubVision(clock=Clock())
    vision.push(2, message())
    det, est = vision.observe(DroneState(id=2))
    assert det.confidence == 0.8 and np.allclose(est, (10, 0, 20), atol=1e-2)
    assert vision.observe(DroneState(id=2)) is None          # ya se consumió


def test_nothing_new_is_none_but_an_empty_frame_is_a_real_observation():
    vision = HubVision(clock=Clock())
    assert vision.observe(DroneState(id=0)) is None
    vision.push(0, message(empty=True))
    assert vision.observe(DroneState(id=0)) == (None, None)


def test_detection_without_pose_is_dropped_and_counted():
    vision = HubVision(clock=Clock())
    vision.push(0, message(with_frame=False))
    assert vision.observe(DroneState(id=0)) is None
    assert vision.dropped_no_pose == 1


def test_empty_frame_without_pose_still_counts_as_not_seeing_anyone():
    vision = HubVision(clock=Clock())
    vision.push(0, message(empty=True, with_frame=False))
    assert vision.observe(DroneState(id=0)) == (None, None)


def test_old_observations_are_discarded():
    clock = Clock()
    vision = HubVision(max_age_s=1.0, clock=clock)
    vision.push(0, message())
    clock.t = 1.5
    assert vision.observe(DroneState(id=0)) is None
    assert vision.dropped_stale == 1


def test_only_the_latest_message_per_drone_is_kept():
    vision = HubVision(clock=Clock())
    vision.push(0, message(conf=0.5))
    vision.push(0, message(conf=0.9))
    det, _ = vision.observe(DroneState(id=0))
    assert det.confidence == 0.9


def test_each_drone_has_its_own_slot():
    vision = HubVision(clock=Clock())
    vision.push(0, message(conf=0.4))
    vision.push(1, message(conf=0.9))
    assert vision.observe(DroneState(id=1))[0].confidence == 0.9
    assert vision.observe(DroneState(id=0))[0].confidence == 0.4


def test_other_classes_are_ignored():
    vision = HubVision(clock=Clock())
    msg = message()
    msg["detections"][0]["class"] = "car"
    vision.push(0, msg)
    assert vision.observe(DroneState(id=0)) == (None, None)