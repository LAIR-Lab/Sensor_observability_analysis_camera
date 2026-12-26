"""Maths tests. No ROS needed:  python3 -m pytest test/test_soa_core.py"""

import itertools
import os

import numpy as np
import pytest

from soa_general import soa_core as core
from soa_general.robot_model import RobotModel, is_red, rpy_to_matrix

HERE = os.path.dirname(__file__)
SO101 = open(os.path.join(HERE, "data", "so101.urdf")).read()


def so101(cameras=("camera_1", "camera_2", "camera_3")):
    model = RobotModel(SO101)
    cams = [core.Camera(n, n, model.cameras[n].fov, offset=model.cameras[n].offset,
                        width=640, height=480) for n in cameras]
    pois = [core.Point(n, link=n, offset=s.offset, radius=s.radius)
            for n, s in model.spheres.items() if is_red(s.rgb)]
    return model, cams, pois


def random_robot(rng, n_joints, n_cams):
    """A random arm: tilted axes, mixed joint types, one mimic joint, a side branch."""

    vec = lambda s=1.0: " ".join(f"{v:.6f}" for v in rng.normal(size=3) * s)
    out = ['<robot name="r"><link name="l0"/>']
    for i in range(n_joints):
        kind = rng.choice(["revolute", "continuous", "prismatic"])
        parent = f"l{i}" if i != 3 else "l1"          # joint 3 starts a branch
        out.append(f'<link name="l{i + 1}"/><joint name="j{i}" type="{kind}">'
                   f'<origin xyz="{vec(.2)}" rpy="{vec()}"/><parent link="{parent}"/>'
                   f'<child link="l{i + 1}"/><axis xyz="{vec()}"/>'
                   f'<limit lower="-2" upper="2" effort="1" velocity="1"/>'
                   + ('<mimic joint="j0" multiplier="-0.7" offset="0.1"/>' if i == 2 else "")
                   + '</joint>')
    for c in range(n_cams):
        out.append(f'<link name="c{c}"/><joint name="f{c}" type="fixed">'
                   f'<origin xyz="{vec(.1)}" rpy="{vec()}"/>'
                   f'<parent link="l{rng.integers(1, n_joints + 1)}"/>'
                   f'<child link="c{c}"/></joint>')
    return RobotModel("".join(out) + "</robot>")


def test_finds_cameras_and_red_spheres_by_itself():
    model, _, pois = so101()
    assert list(model.cameras) == ["camera_1", "camera_2", "camera_3"]
    assert [p.name for p in pois] == ["red_sphere", "red_sphere_2"]
    # red camera meshes are not spheres, and the black sphere is commented out
    assert list(model.spheres) == ["red_sphere", "red_sphere_2"]
    assert model.root == "world"
    assert model.movable == [f"joint_{i}" for i in range(6)]
    assert model.moving_joints("camera_2") == ["joint_0", "joint_1", "joint_2"]


def test_jacobian_matches_numerical_motion_on_random_robots():
    rng = np.random.default_rng(0)
    for _ in range(40):
        model = random_robot(rng, 7, 1)
        names = model.movable
        q = dict(zip(names, rng.uniform(-1.5, 1.5, len(names))))
        t, jac = model.pose_and_jacobian("c0", q, names)
        h = 1e-6
        for i, n in enumerate(names):
            up, down = dict(q), dict(q)
            up[n] += h
            down[n] -= h
            a = model.pose_and_jacobian("c0", up, names)[0]
            b = model.pose_and_jacobian("c0", down, names)[0]
            v = (a[:3, 3] - b[:3, 3]) / (2 * h)
            w = (a[:3, :3] - b[:3, :3]) / (2 * h) @ t[:3, :3].T
            assert np.allclose(v, jac[:3, i], atol=1e-7)
            assert np.allclose([w[2, 1], w[0, 2], w[1, 0]], jac[3:, i], atol=1e-7)


@pytest.mark.parametrize("group", ["poi", "camera"])
@pytest.mark.parametrize("score", list(core.SCORES))
def test_gradient_matches_finite_differences_for_any_size(group, score):
    """1-4 POIs x 1-4 cameras x random robots x every reduction, with obstacles."""

    rng = np.random.default_rng(hash_seed(group, score))
    modes = ["sum", "mean", "min", "max"]
    checked = 0
    for m, n in itertools.product(range(1, 5), range(1, 5)):
        model = random_robot(rng, 6, n)
        names = model.movable
        cams = [core.Camera(f"c{i}", f"c{i}", rng.uniform(.6, 1.6)) for i in range(n)]
        pois = [core.Point(f"p{i}", rng.normal(size=3)) for i in range(m)]
        if m > 1:                                       # one POI carried by the robot
            pois[-1] = core.Point("carried", link="l2", offset=np.eye(4))
        obstacles = [core.Point("o", rng.normal(size=3) * .6, radius=.3)]
        cfg = core.Config(score=score, camera_reduce=str(rng.choice(modes)),
                          poi_reduce=str(rng.choice(modes)), group_by=group,
                          sharpness=float(rng.uniform(5, 25)))
        q = dict(zip(names, rng.uniform(-1.5, 1.5, len(names))))
        r = core.evaluate(model, q, names, cams, pois, obstacles, cfg)
        assert r.S.shape == (m, n) and r.J.shape == (m, n, len(names))
        assert r.J_S.shape == ((m if group == "poi" else n), len(names))
        err = core.finite_difference_error(model, q, names, cams, pois, obstacles, cfg)
        if err is not None:
            assert err < 1e-5 * max(1.0, np.abs(r.J_S).max())
            checked += 1
    assert checked >= 12


def hash_seed(*words):
    return sum(ord(c) * (i + 1) for i, c in enumerate("".join(words)))


def test_matches_the_whiteboard_picture():
    """S[p, c], S_p = cam1->p + cam2->p, and J_S rows = sum of the pair rows."""

    model, cams, pois = so101(("camera_2", "camera_3"))
    q = dict(zip(model.movable, [.3, .2, -.1, .3, .2, 0]))
    r = core.evaluate(model, q, model.movable, cams, pois)
    assert r.S.shape == (2, 2)
    assert r.rows == ["red_sphere", "red_sphere_2"]
    assert np.allclose(r.S_vec, [r.S[0, 0] + r.S[0, 1], r.S[1, 0] + r.S[1, 1]])
    assert np.allclose(r.J_S[0], r.J[0, 0] + r.J[0, 1])
    assert np.allclose(r.J_S[1], r.J[1, 0] + r.J[1, 1])
    assert r.J_S.shape == (2, 6)
    assert r.value_max == 2.0
    assert np.allclose(r.J_S[:, 5], 0)                  # the gripper moves no camera


# /soa/value logged from Gazebo on 25-26 Dec 2026 with soa_jacobian_cam_general.py:
# camera_3 on red_sphere, camera_2 on red_sphere_2, soft minimum with k = 20.
GAZEBO_LOG = [
    ((0, 0, 0, 0, 0), -0.1701535805), ((.2, 0, 0, 0, 0), -0.0267943301),
    ((.2, -.1, 0, 0, 0), -0.1516032850), ((.2, .1, 0, 0, 0), 0.0760994783),
    ((.3, .2, 0, 0, 0), 0.2589188482), ((.4, .2, 0, 0, 0), 0.3631008674),
    ((.4, .2, 0, -.1, 0), 0.2768809100), ((.5, .2, 0, 0, 0), 0.4661520690),
    ((.6, .2, 0, 0, 0), 0.5529917103), ((.6, .2, 0, .1, 0), 0.6435525454),
    ((.6, .2, 0, .2, 0), 0.7200642927), ((.7, .2, 0, .2, 0), 0.6734456649),
    ((.6, .2, 0, .3, 0), 0.7685803249), ((.6, .3, 0, .3, 0), 0.7887660969),
    ((.6, .4, 0, .3, 0), 0.7954422627), ((.6, .4, 0, .3, .05), 0.8036994715),
    ((.6, .4, -.05, .3, .05), 0.8063192345), ((.6, .4, -.05, .3, .15), 0.8126077901),
    ((.55, .4, -.05, .3, .15), 0.8400963396), ((.55, .4, -.05, .3, .25), 0.8437792206),
    ((.55, .4, -.05, .4, .25), 0.8690939649), ((.45, .4, -.05, .4, .25), 0.8909427021),
    ((.45, .4, -.05, .45, .25), 0.8984066710), ((.45, .4, -.05, .45, .35), 0.9527452842),
    ((0, -.1, 0, 0, 0), -0.2744283632), ((0, -.2, 0, 0, 0), -0.3892717559),
    ((0, -.3, 0, 0, 0), -0.5117411283), ((0, -.4, 0, 0, 0), -0.6358154751),
]
PAIRED = core.Config(pairs=("red_sphere:camera_3", "red_sphere_2:camera_2"))


def test_reproduces_every_score_logged_from_gazebo():
    model, cams, pois = so101(("camera_2", "camera_3"))
    for q5, logged in GAZEBO_LOG:
        q = dict(zip(model.movable, (*q5, 0.0)))
        r = core.evaluate(model, q, model.movable, cams, pois, config=PAIRED)
        assert abs(r.value - logged) < 1e-8, q5


def test_predicts_where_the_spheres_appeared_in_the_gazebo_images():
    """Sphere centres measured in the two images saved at the final pose of run 2."""

    model, cams, pois = so101(("camera_2", "camera_3"))
    q = dict(zip(model.movable, (.45, .4, -.05, .45, .35, 0)))
    r = core.evaluate(model, q, model.movable, cams, pois)
    seen = {("red_sphere", "camera_3"): (324, 242), ("red_sphere_2", "camera_2"): (314, 232)}
    for (p, c), uv in seen.items():
        got = r.pixels[r.pois.index(p), r.cameras.index(c)]
        assert np.linalg.norm(got - uv) < 3.0, (p, c, got)


def test_obstacle_hides_only_what_is_behind_it():
    model, cams, pois = so101(("camera_3",))
    q = dict(zip(model.movable, (.45, .4, -.05, .45, .35, 0)))
    eye = model.pose_and_jacobian("camera_3", q, model.movable)[0][:3, 3]
    target = pois[0].locate(model, q, model.movable)[0]
    between = core.Point("o", eye + .5 * (target - eye), radius=.03)
    beside = core.Point("o", eye + .5 * (target - eye) + [0, 0, .2], radius=.03)
    beyond = core.Point("o", eye + 1.5 * (target - eye), radius=.03)
    hidden = [core.evaluate(model, q, model.movable, cams, pois, [o]).blocked[0, 0]
              for o in (between, beside, beyond)]
    assert hidden[0] > .95 and hidden[1] < .01 and hidden[2] < .01


def test_bad_settings_are_refused():
    for bad in (dict(score="x"), dict(camera_reduce="x"), dict(group_by="x"),
                dict(sharpness=0), dict(pairs=("red_sphere",))):
        with pytest.raises(ValueError):
            core.Config(**bad)
    model, cams, pois = so101()
    q = dict.fromkeys(model.movable, 0.0)
    with pytest.raises(ValueError):
        core.evaluate(model, q, model.movable, cams, pois,
                      config=core.Config(pairs=("nothing:here",)))


def test_rpy_convention():
    r = rpy_to_matrix(.3, -.4, .5)
    assert np.allclose(r @ r.T, np.eye(3)) and np.isclose(np.linalg.det(r), 1)
    assert np.allclose(rpy_to_matrix(0, 0, np.pi / 2) @ [1, 0, 0], [0, 1, 0])


def test_local_model_predicts_small_steps():
    """The controller's prediction: exact slope, and still good for a few degrees."""

    rng = np.random.default_rng(2)
    model, cams, pois = so101()
    names, cfg = model.movable, core.Config()
    errors, slopes = [], []
    for _ in range(60):
        q = rng.uniform(-1, 1, 6)
        r = core.evaluate(model, dict(zip(names, q)), names, cams, pois, config=cfg)
        local = core.LocalModel.from_result(r, cams, cfg)
        step = rng.uniform(-1, 1, 6)
        value = lambda s: core.evaluate(model, dict(zip(names, q + s)), names, cams, pois,
                                        config=cfg).value
        assert abs(local(np.zeros(6))[0] - r.value) < 2e-3
        if r.theta.min() > np.deg2rad(5):
            assert np.allclose(local(np.zeros(6))[1], r.grad, atol=2e-3)
        large = step * np.deg2rad(5)
        errors.append(abs(local(large)[0] - value(large)))
        slopes.append(abs(value(large) - r.value))
    assert np.median(errors) < 0.1 * np.median(slopes)
