import numpy as np
import pytest

from control_adapter import ControlAdapter
from control_config import ControlConfig
from coverage import convex_hull, load_polygon, plan_coverage, polygon_lanes, _z_extent

CFG = ControlConfig()
TRIANGLE = [(-140.0, -80.0), (60.0, -85.0), (115.0, 100.0)]


def _inside(hull, x, z, eps=1e-6):
    ext = _z_extent(hull, x)
    return ext is not None and ext[0] - eps <= z <= ext[1] + eps


def test_rectangle_polygon_gives_same_lanes_as_rectangle():
    rect = plan_coverage(3, 120, 90, CFG, origin=(-90, -70))
    poly = plan_coverage(3, 0, 0, CFG, polygon=[(-90, -70), (30, -70), (30, 20), (-90, 20)])
    for a, b in zip(rect, poly):
        assert np.allclose(np.array(a), np.array(b))


def test_triangle_lanes_stay_inside_the_triangle():
    hull = convex_hull(TRIANGLE)
    for plan in plan_coverage(3, 0, 0, CFG, polygon=TRIANGLE):
        for w in plan:
            assert _inside(hull, w[0], w[2])


def test_triangle_lanes_come_in_pairs_with_one_altitude_per_drone():
    for i, plan in enumerate(plan_coverage(3, 0, 0, CFG, polygon=TRIANGLE)):
        assert len(plan) % 2 == 0 and all(plan[k][0] == plan[k + 1][0] for k in range(0, len(plan), 2))
        assert {float(w[1]) for w in plan} == {CFG.base_alt + CFG.alt_step * i}


def test_triangle_work_is_balanced_between_drones():
    lengths = [sum(abs(p[k + 1][2] - p[k][2]) for k in range(0, len(p), 2))
               for p in plan_coverage(3, 0, 0, CFG, polygon=TRIANGLE)]
    longest_lane = max(z1 - z0 for _, z0, z1 in polygon_lanes(convex_hull(TRIANGLE), CFG.lane_spacing))
    assert max(lengths) - min(lengths) <= longest_lane


def test_drones_do_not_share_lanes_in_a_polygon():
    xs = [{round(float(w[0]), 3) for w in p} for p in plan_coverage(3, 0, 0, CFG, polygon=TRIANGLE)]
    assert not (xs[0] & xs[1]) and not (xs[1] & xs[2]) and not (xs[0] & xs[2])


def test_hull_of_a_cloud_ignores_inner_points():
    cloud = TRIANGLE + [(0.0, 0.0), (10.0, 10.0), (-50.0, -20.0)]
    assert sorted(convex_hull(cloud)) == sorted(TRIANGLE)


def test_degenerate_or_tiny_polygons_are_rejected():
    with pytest.raises(ValueError):
        convex_hull([(0, 0), (1, 1), (2, 2)])
    with pytest.raises(ValueError):
        plan_coverage(3, 0, 0, CFG, polygon=[(0, 0), (6, 0), (3, 4)])        # cabe un solo carril


def test_load_polygon_accepts_list_and_unity_export(tmp_path):
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    a.write_text("[[-140,-80],[60,-85],[115,100]]")
    b.write_text('{"unitsPerMeter": 159, "polygon": [[-140,-80],[60,-85],[115,100]]}')
    assert sorted(load_polygon(a)) == sorted(load_polygon(b)) == sorted(TRIANGLE)


def test_adapter_flies_the_polygon_plan():
    ad = ControlAdapter(polygon=TRIANGLE)
    ad.on_state({"drones": [{"id": i, "pos": [0, 10, 0], "mode": "auto"} for i in range(3)]})
    hull = convex_hull(TRIANGLE)
    for agent in ad.model.agents:
        assert all(_inside(hull, w[0], w[2]) for w in agent.state.waypoints)


def test_adapter_logs_which_area_it_flies(caplog):
    import logging
    with caplog.at_level(logging.INFO, logger="control.adapter"):
        ad = ControlAdapter(polygon=TRIANGLE)
        ad.on_state({"drones": [{"id": i, "pos": [0, 10, 0], "mode": "auto"} for i in range(3)]})
        ControlAdapter(width=120, depth=90, origin=(-90, -70)).on_state(
            {"drones": [{"id": i, "pos": [0, 10, 0], "mode": "auto"} for i in range(3)]})
    texts = " | ".join(r.getMessage() for r in caplog.records)
    assert "polígono de 3 puntos" in texts and "rectángulo 120 x 90 m desde x=-90, z=-70" in texts
