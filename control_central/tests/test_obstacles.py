import json

import numpy as np
import pytest

from obstacles import Box, boxes_from_dicts, load_obstacles, segment_clear, segment_hits_box

BOX = Box.from_center_size((10, 5, 10), (4, 10, 4))          # x 8-12, y 0-10, z 8-12


def test_box_from_center_size_and_contains():
    assert BOX.lo == (8.0, 0.0, 8.0) and BOX.hi == (12.0, 10.0, 12.0)
    assert BOX.contains((10, 5, 10)) and BOX.contains((8, 0, 12))        # el borde cuenta
    assert not BOX.contains((7.9, 5, 10)) and not BOX.contains((10, 10.1, 10))


def test_inflate_grows_every_side():
    big = BOX.inflate(2.5)
    assert big.lo == (5.5, -2.5, 5.5) and big.hi == (14.5, 12.5, 14.5)


@pytest.mark.parametrize("a, b, hits", [
    ((0, 5, 10), (20, 5, 10), True),               # lo atraviesa
    ((0, 5, 0), (20, 5, 0), False),                # pasa por un lado
    ((0, 15, 10), (20, 15, 10), False),            # pasa por encima
    ((10, 20, 10), (10, -5, 10), True),            # baja vertical sobre la caja
    ((10, 5, 10), (30, 5, 10), True),              # empieza adentro
    ((0, 5, 8), (20, 5, 8), True),                 # roza el borde: cuenta (conservador)
    ((0, 5, 7.99), (20, 5, 7.99), False),
    ((0, 5, 10), (5, 5, 10), False),               # se queda corto
    ((8, 5, 10), (8, 5, 10), True),                # segmento de largo cero dentro del borde
])
def test_segment_box_intersection(a, b, hits):
    assert segment_hits_box(a, b, BOX) is hits


def test_segment_clear_checks_every_box():
    other = Box.from_center_size((10, 5, 30), (4, 10, 4))
    assert segment_clear((0, 5, 0), (20, 5, 0), [BOX, other])
    assert not segment_clear((10, 5, 0), (10, 5, 40), [BOX, other])


def test_boxes_from_dicts_accepts_center_size_and_min_max():
    boxes = boxes_from_dicts([{"center": [10, 5, 10], "size": [4, 10, 4]},
                              {"min": [0, 0, 0], "max": [2, 2, 2]}])
    assert boxes[0] == BOX and boxes[1] == Box((0.0, 0.0, 0.0), (2.0, 2.0, 2.0))


def test_boxes_from_dicts_rejects_bad_items():
    with pytest.raises(ValueError):
        boxes_from_dicts([{"centro": [0, 0, 0]}])


def test_load_obstacles_reads_json_and_validates(tmp_path):
    good = tmp_path / "ok.json"
    good.write_text(json.dumps([{"center": [1, 2, 3], "size": [1, 1, 1]}]))
    assert load_obstacles(good) == [{"center": [1, 2, 3], "size": [1, 1, 1]}]
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps([{"x": 1}]))
    with pytest.raises(ValueError):
        load_obstacles(bad)