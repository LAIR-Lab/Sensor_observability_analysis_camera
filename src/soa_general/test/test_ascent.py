"""Controller logic tests on the SO-101 model. No ROS needed."""

import os

import numpy as np
import pytest

from soa_general import soa_core as core
from soa_general.ascent import STRATEGIES, Ascent, AscentConfig, Observation
from soa_general.guard import ArmGuard
from soa_general.robot_model import (RobotModel, axis_angle_to_matrix, is_red,
                                     make_transform)

URDF = open(os.path.join(os.path.dirname(__file__), "data", "so101.urdf")).read()
MODEL = RobotModel(URDF)
NAMES = MODEL.movable
LOW, HIGH = MODEL.limits(NAMES)
POIS = [core.Point(n, link=n) for n, s in MODEL.spheres.items() if is_red(s.rgb)]


def cameras(*names):
    return [core.Camera(n, n, MODEL.cameras[n].fov) for n in names]


GUARD = ArmGuard(MODEL, NAMES, floor=0.03, clearance=0.05)
GUARD.spheres = [(p.locate(MODEL, dict.fromkeys(NAMES, 0.0), NAMES)[0], 0.02) for p in POIS]


def lowest_margin(q):
    """Smallest margin among the points that the joints can move."""
    margins, slopes = GUARD(q)
    return margins[np.abs(slopes).sum(axis=1) > 1e-9].min()


def climb(q, cams, config=None, believed=MODEL, guard=GUARD):
    """Run a climb with ideal motion. `believed` is the robot the Jacobian assumes."""

    cfg, a = core.Config(), Ascent(LOW, HIGH, config, guard)
    path = []
    while True:
        r = core.evaluate(MODEL, dict(zip(NAMES, q)), NAMES, cams, POIS, config=cfg)
        b = core.evaluate(believed, dict(zip(NAMES, q)), NAMES, cams, POIS, config=cfg)
        path.append((q, r.value))
        model = core.LocalModel(r.aim, b.J_aim, r.penalty, r.J_block,
                                [c.fov for c in cams], r.mask, cfg)
        action = a.update(Observation(np.array(q), r.value, b.grad, b.J_S,
                                      r.row_weights, model))
        if action.kind != "move":
            return a, action, path
        q = action.q


def starts(count, seed=4):
    rng, found = np.random.default_rng(seed), []
    while len(found) < count:
        q = rng.uniform(LOW, HIGH)
        if lowest_margin(q) > 0.02:
            found.append(q)
    return found


def test_picture_2x2_reaches_the_known_best_from_home():
    a, action, _ = climb(np.zeros(6), cameras("camera_2", "camera_3"))
    assert action.kind == "done" and a.moves <= 30
    assert a.best.value > 1.78                      # best found by a global search: 1.782


def test_three_cameras_from_home():
    a, action, _ = climb(np.zeros(6), cameras("camera_1", "camera_2", "camera_3"))
    assert action.kind == "done" and a.moves <= 20 and a.best.value > 2.19


@pytest.mark.parametrize("strategy", list(STRATEGIES))
def test_never_ends_lower_and_respects_every_limit(strategy):
    cfg = AscentConfig(strategy=strategy)
    for q in starts(6):
        a, action, path = climb(q, cameras("camera_2", "camera_3"), cfg)
        qs = np.array([p[0] for p in path])
        assert action.kind == "done"
        assert a.best.value >= path[0][1]
        assert (qs >= np.minimum(LOW, q) - 1e-9).all() and (qs <= np.maximum(HIGH, q) + 1e-9).all()
        assert min(map(lowest_margin, qs)) > -1e-5
        assert a.moves <= cfg.max_moves


def test_wrong_jacobian_is_reported_from_home():
    """The Robotics Toolbox axis fault of December 2026: 1 rad about the axis itself."""

    wrong = RobotModel(URDF)
    for j in wrong.joints.values():
        if j.type == "revolute" and np.count_nonzero(j.axis) > 1:
            j.origin = j.origin @ make_transform(axis_angle_to_matrix(j.axis, 1.0))
            j.axis = np.array([0.0, 0.0, 1.0])
    _, action, _ = climb(np.zeros(6), cameras("camera_2", "camera_3"), believed=wrong)
    assert action.kind == "fault" or "WARNING" in action.message


def test_no_false_alarm_with_the_right_jacobian():
    for q in starts(12, seed=9):
        _, action, _ = climb(q, cameras("camera_1", "camera_2", "camera_3"))
        assert action.kind == "done" and "WARNING" not in action.message


def test_point_that_is_always_below_the_floor_does_not_disturb():
    def guard(q):
        m, g = GUARD(q)
        return np.append(m, -0.01), np.vstack([g, np.zeros(6)])
    a, action, _ = climb(np.zeros(6), cameras("camera_2", "camera_3"), guard=guard)
    assert action.kind == "done" and a.best.value > 1.78


def test_blocked_direction_is_not_used():
    a = Ascent(LOW, HIGH, None, None)
    a.report_blocked(0, +1)
    region = a._region(np.zeros(6))
    assert region.high[0] == 0 and region.low[0] < 0


def test_kicks_get_out_of_dead_ends():
    cams = cameras("camera_1", "camera_2", "camera_3")
    plain, kicked = [], []
    for q in starts(10, seed=21):
        a, _, _ = climb(q, cams)
        plain.append(a.best.value)
        b, action, _ = climb(q, cams, AscentConfig(kicks=4))
        kicked.append(b.best.value)
        assert b.moves > a.moves and b.kicks_left == 0
    assert np.min(np.subtract(kicked, plain)) > -1e-6 and np.mean(kicked) > np.mean(plain)


def test_guard_gradients():
    rng = np.random.default_rng(1)
    for q in rng.uniform(LOW, HIGH, (20, 6)):
        _, slopes = GUARD(q)
        for i in range(6):
            h = 1e-6 * np.eye(6)[i]
            assert np.allclose((GUARD(q + h)[0] - GUARD(q - h)[0]) / 2e-6, slopes[:, i], atol=1e-6)


def test_following_a_moving_sphere_never_touches_it():
    """Without the guard the camera ends up 2 mm from the centre of the sphere."""

    cams, cfg, cycle = cameras("camera_3"), core.Config(), 0.1
    for start in (0.0, 3.0):
        guard = ArmGuard(MODEL, NAMES, floor=0.02, clearance=0.05)
        a = Ascent(LOW, HIGH, AscentConfig(tracking=True), guard)
        q, off, near = np.array([.45, .4, 0, .45, .35, 0]), [], []
        for t in np.arange(0, 40, cycle):
            w = 2 * np.pi * (t + start) / 10
            at = np.array([.17 + .06 * np.cos(w), -.36 + .06 * np.sin(w), .1])
            poi = [core.Point("target", position=at)]
            r = core.evaluate(MODEL, dict(zip(NAMES, q)), NAMES, cams, poi, config=cfg)
            off.append(r.theta[0, 0])
            guard.spheres = [(at, 0.02)]
            near.append(guard(q)[0].min())
            action = a.update(Observation(q, r.value, r.grad, r.J_S, r.row_weights,
                                          core.LocalModel.from_result(r, cams, cfg)))
            q = action.q
        assert min(near[20:]) > -0.01               # the sphere moves 4 mm per cycle
        assert np.degrees(np.max(off[100:])) < 12


def test_target_and_bad_settings():
    a, action, _ = climb(np.zeros(6), cameras("camera_2", "camera_3"), AscentConfig(target=1.0))
    assert "target" in action.message and 1.0 <= a.best.value < 1.78
    with pytest.raises(ValueError):
        AscentConfig(strategy="x")
    with pytest.raises(ValueError):
        AscentConfig(step_min=0.2, step_start=0.1)
