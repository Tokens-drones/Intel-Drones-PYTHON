import numpy as np
import pytest

from obstacles import Box, segment_clear
from pathfinding import GridPlanner

WALL = [Box.from_center_size((45, 15, 30), (4, 30, 40))]       # x 43-47, y 0-30, z 10-50


def length(a, points):
    chain = [np.asarray(a, dtype=float)] + [np.asarray(p, dtype=float) for p in points]
    return sum(float(np.linalg.norm(q - p)) for p, q in zip(chain, chain[1:]))


def test_without_obstacles_the_path_is_just_the_goal_and_no_search_runs():
    path = GridPlanner([]).plan((0, 10, 0), (90, 10, 60))
    assert path.kind == "direct" and len(path.points) == 1 and path.expansions == 0
    assert np.allclose(path.points[0], (90, 10, 60))


def test_a_low_wall_below_the_flight_level_does_not_force_a_detour():
    low = [Box.from_center_size((45, 2, 30), (4, 4, 40))]            # alto 4 m, vuelo a 10 m
    assert GridPlanner(low).plan((20, 10, 30), (70, 10, 30)).kind == "direct"


def test_a_tall_wall_forces_a_detour_that_never_touches_it():
    planner = GridPlanner(WALL)
    start, goal = (20, 12, 30), (70, 12, 30)
    path = planner.plan(start, goal)
    assert path.kind == "astar" and len(path.points) >= 2
    assert np.allclose(path.points[-1], goal)                         # termina EXACTAMENTE en la meta
    chain = [np.array(start, dtype=float)] + path.points
    for p, q in zip(chain, chain[1:]):
        assert segment_clear(p, q, planner.inflated), "un tramo atraviesa el margen de seguridad"
    assert 50.0 < path.length < 90.0                                   # más larga que la recta, pero razonable


def test_the_detour_is_the_shortest_one_not_just_a_valid_one():
    # pared corta en z: rodearla por z=10 cuesta mucho menos que por z=50 o por arriba
    short = [Box.from_center_size((45, 15, 12), (4, 30, 8))]          # z 8-16
    path = GridPlanner(short).plan((20, 12, 12), (70, 12, 12))
    assert path.length < 50.0 * 1.15                                   # casi la recta (50 m)
    assert any(abs(p[2] - 12) > 4 or p[1] > 20 for p in path.points)  # y sí rodea


def test_astar_cost_equals_dijkstra_on_random_layouts():
    # Dijkstra explora sin guía: se le da un problema chico y sin tope de expansiones.
    rng = np.random.default_rng(7)
    checked, a_exp, d_exp = 0, 0, 0
    for _ in range(12):
        boxes = [Box.from_center_size((rng.uniform(8, 50), rng.uniform(5, 18), rng.uniform(5, 35)),
                                      (rng.uniform(3, 12), rng.uniform(10, 30), rng.uniform(3, 12)))
                 for _ in range(5)]
        planner = GridPlanner(boxes, voxel=4.0, margin=2.0, search_margin=12.0, max_expansions=10**7)
        s, e = planner._index((2, 12, 5)), planner._index((56, 12, 40))
        if not planner._free_voxel(s) or not planner._free_voxel(e):
            continue
        astar, dijkstra = planner._astar(s, e, 1.0), planner._astar(s, e, 0.0)
        assert (astar is None) == (dijkstra is None)
        if astar is None:
            continue
        assert astar[2] == pytest.approx(dijkstra[2], abs=1e-6)        # misma longitud óptima
        a_exp, d_exp, checked = a_exp + astar[1], d_exp + dijkstra[1], checked + 1
    assert checked >= 6
    assert a_exp < d_exp                                               # y la heurística sí ahorra trabajo


def test_every_planned_path_is_collision_free_on_random_layouts():
    rng = np.random.default_rng(3)
    found = 0
    for _ in range(40):
        boxes = [Box.from_center_size((rng.uniform(10, 80), rng.uniform(5, 18), rng.uniform(8, 52)),
                                      (rng.uniform(3, 14), rng.uniform(10, 36), rng.uniform(3, 14)))
                 for _ in range(7)]
        planner = GridPlanner(boxes)
        a = np.array([rng.uniform(0, 90), rng.uniform(6, 25), rng.uniform(0, 60)])
        b = np.array([rng.uniform(0, 90), rng.uniform(6, 25), rng.uniform(0, 60)])
        if not (planner.point_free(a) and planner.point_free(b)):
            continue
        path = planner.plan(a, b)
        if path is None:
            continue
        found += 1
        chain = [a] + path.points
        assert np.allclose(chain[-1], b) or path.snapped
        for p, q in zip(chain, chain[1:]):
            assert segment_clear(p, q, planner.inflated)
        assert all(planner.min_alt - 1e-9 <= p[1] <= planner.max_alt + 1e-9 for p in path.points)
        assert path.length >= float(np.linalg.norm(b - a)) - 1e-9      # nunca más corta que la recta
    assert found >= 15


def test_smoothing_never_makes_the_path_longer():
    planner = GridPlanner(WALL)
    raw = planner.plan((20, 12, 30), (70, 12, 30), smooth=False)
    smooth = planner.plan((20, 12, 30), (70, 12, 30), smooth=True)
    assert smooth.length <= raw.length + 1e-9 and len(smooth.points) <= len(raw.points)


def _sealed_room():
    return [Box.from_center_size(c, s) for c, s in [
        ((60, 15, 30), (1, 40, 42)), ((90, 15, 30), (1, 40, 42)),
        ((75, 15, 10), (31, 40, 1)), ((75, 15, 50), (31, 40, 1)),
        ((75, 35, 30), (31, 1, 42))]]


def test_a_goal_sealed_inside_a_room_is_unreachable():
    assert GridPlanner(_sealed_room()).plan((20, 12, 30), (75, 12, 30), snap_goal=False) is None


def test_goal_inside_an_obstacle_snaps_to_the_nearest_free_point_or_is_refused():
    planner = GridPlanner(WALL)
    inside = (45, 12, 30)
    assert planner.plan((20, 12, 30), inside, snap_goal=False) is None
    path = planner.plan((20, 12, 30), inside, snap_goal=True)
    assert path is not None and path.snapped
    end = path.points[-1]
    assert planner.point_free(end) and np.linalg.norm(end - np.array(inside)) < 12


def test_a_start_inside_the_safety_margin_can_still_get_out():
    planner = GridPlanner(WALL)
    start = (41.0, 12, 30)                          # a 2 m de la pared: dentro del margen de 2.5 m
    assert not planner.point_free(start)
    path = planner.plan(start, (20, 12, 30))
    assert path is not None and np.allclose(path.points[-1], (20, 12, 30))


def test_search_limit_returns_none_instead_of_hanging():
    planner = GridPlanner(_sealed_room(), max_expansions=200)
    assert planner.plan((20, 12, 30), (75, 12, 30), snap_goal=False) is None


def test_flight_ceiling_is_respected_so_a_taller_wall_must_be_walked_around():
    skyscraper = [Box.from_center_size((45, 30, 30), (4, 60, 20))]    # z 20-40, más alto que max_alt (40)
    path = GridPlanner(skyscraper).plan((20, 12, 30), (70, 12, 30))
    assert path is not None and all(p[1] <= 40.0 + 1e-9 for p in path.points)
    assert any(p[2] < 17.5 or p[2] > 42.5 for p in path.points)         # rodeó por un lado


def test_a_free_goal_next_to_a_wall_is_reached_exactly_not_snapped_away():
    planner = GridPlanner(WALL)
    goal = np.array([49.6, 12.0, 30.0])         # libre (a 2.6 m de la pared) pero su vóxel queda bloqueado
    assert planner.point_free(goal) and not planner._free_voxel(planner._index(goal))
    path = planner.plan((70, 12, 30), goal)
    assert path is not None and not path.snapped
    assert np.allclose(path.points[-1], goal)