"""SOA maths for any number of points of interest (POIs) and cameras. No ROS.

With M POIs and N cameras (the whiteboard picture):

             cam1      cam2                       S_p1 = cam1->P1 + cam2->P1
    S = P1 [ cam1->P1  cam2->P1 ]        S_vec =  S_p2 = cam1->P2 + cam2->P2
        P2 [ cam1->P2  cam2->P2 ]
                                         dS_vec/dt = J_S * dtheta/dt
    J_S[p, j] = dS_p / dtheta_j          (one row per POI, one column per joint)

Two steps then give the single number the controller climbs:
    1. combine the cameras of each POI   (camera_reduce, default "sum" = the picture)
    2. combine the POIs                  (poi_reduce, default "min" = worst POI first)
Both have exact gradients.

LocalModel predicts the score a little way from the current pose. It follows the
aim error of every camera/POI pair instead of only the slope of the score, so it
knows that a camera already on target should stay on target.
"""

from dataclasses import dataclass, field

import numpy as np

from soa_general.robot_model import skew

# The linear score has a sharp peak at perfect aim, where its gradient has no
# direction. Within this angle the published gradient is faded out smoothly.
AIM_GUARD = np.deg2rad(2.0)


# ------------------------------------------------------------ score functions
#
# Each takes the angle theta between the optical axis and the POI [rad] and the
# camera's field of view, and returns the score and its derivative d/dtheta.
# To add one, write the function and put it in SCORES (and in PEAKED if its
# derivative is not zero at theta = 0).

def _linear(theta, fov):
    """1 at perfect aim, 0.5 at the edge of the view, below 0 beyond one fov."""
    return 1.0 - theta / fov, np.full_like(theta, -1.0 / fov)


def _cosine(theta, fov):
    return np.cos(theta), -np.sin(theta)


def _gaussian(theta, fov):
    sigma = fov / 3.0
    s = np.exp(-0.5 * (theta / sigma) ** 2)
    return s, -s * theta / sigma ** 2


SCORES = {"linear": _linear, "cosine": _cosine, "gaussian": _gaussian}
PEAKED = ("linear",)


# ----------------------------------------------------------------- reductions

def reduce_scores(values, grads, mode, k=20.0, mask=None):
    """Combine scores (n,) with gradients (n, d) into one score and gradient.

    mode: "sum", "mean", "min" (smooth), "max" (smooth). Entries whose mask is
    False are ignored. Returns value, gradient (d,), weights (n,).
    """

    values = np.asarray(values, float)
    use = np.ones(len(values), bool) if mask is None else np.asarray(mask, bool)

    if not use.any():
        raise ValueError("nothing to combine: every entry is masked out")

    w = np.zeros(len(values))

    if mode == "sum":
        w[use] = 1.0
        value = values[use].sum()
    elif mode == "mean":
        w[use] = 1.0 / use.sum()
        value = values[use].mean()
    elif mode in ("min", "max"):
        sign = 1.0 if mode == "max" else -1.0
        z = sign * k * values[use]
        top = z.max()
        e = np.exp(z - top)
        w[use] = e / e.sum()
        value = sign * (top + np.log(e.sum())) / k
    else:
        raise ValueError(f"unknown reduction '{mode}' (use sum, mean, min or max)")

    return float(value), w @ np.asarray(grads, float), w


# ---------------------------------------------------------------------- scene

@dataclass
class Camera:
    name: str
    link: str
    fov: float
    axis: np.ndarray = field(default_factory=lambda: np.array([1.0, 0.0, 0.0]))
    offset: np.ndarray = field(default_factory=lambda: np.eye(4))
    width: int = 0
    height: int = 0


@dataclass
class Point:
    """A POI or obstacle: either a fixed position, or attached to a URDF link."""
    name: str
    position: np.ndarray = None
    link: str = None
    offset: np.ndarray = None
    radius: float = 0.0

    def locate(self, model, q, joints):
        if self.link is None:
            return np.asarray(self.position, float), np.zeros((3, len(joints)))
        t, jac = model.pose_and_jacobian(self.link, q, joints, self.offset)
        return t[:3, 3], jac[:3]


@dataclass
class Config:
    score: str = "linear"
    camera_reduce: str = "sum"      # how the cameras of one POI combine
    poi_reduce: str = "min"         # how the POIs combine
    group_by: str = "poi"           # "poi": rows are POIs; "camera": rows are cameras
    sharpness: float = 20.0         # k of the smooth min / max
    pairs: tuple = ()               # ("poi:camera", ...); empty = every camera sees every POI
    occlusion_weight: float = 1.0
    occlusion_softness: float = 0.2

    def __post_init__(self):
        for mode in (self.camera_reduce, self.poi_reduce):
            if mode not in ("sum", "mean", "min", "max"):
                raise ValueError(f"unknown reduction '{mode}' (use sum, mean, min or max)")
        if self.score not in SCORES:
            raise ValueError(f"unknown score '{self.score}' (use {', '.join(SCORES)})")
        if self.group_by not in ("poi", "camera"):
            raise ValueError("group_by must be 'poi' or 'camera'")
        if self.sharpness <= 0:
            raise ValueError("sharpness must be positive")
        for p in self.pairs:
            if p.count(":") != 1:
                raise ValueError(f"pair '{p}' must look like 'red_sphere:camera_3'")


@dataclass
class Result:
    pois: list
    cameras: list
    joints: list
    S: np.ndarray                   # (M, N) score of each POI for each camera
    theta: np.ndarray               # (M, N) angle off the optical axis [rad]
    J: np.ndarray                   # (M, N, n) gradient of every entry of S
    mask: np.ndarray                # (M, N) which pairs count
    blocked: np.ndarray             # (M, N) 0 = clear line of sight, 1 = hidden
    penalty: np.ndarray             # (M, N) sum over the obstacles
    pixels: np.ndarray              # (M, N, 2) image position, NaN if behind / unknown
    in_view: np.ndarray             # (M, N) inside the image and not hidden
    aim: np.ndarray                 # (M, N, 3) aim error in the camera frame, |aim| = theta
    J_aim: np.ndarray               # (M, N, 3, n) its Jacobian
    J_block: np.ndarray             # (M, N, n) gradient of the occlusion penalty
    rows: list                      # names of the rows of S_vec
    S_vec: np.ndarray               # (R,)
    J_S: np.ndarray                 # (R, n)
    row_weights: np.ndarray         # (R,) d value / d S_vec
    value: float                    # the number to climb
    grad: np.ndarray                # (n,) its gradient
    value_max: float                # value if every camera were aimed perfectly


# ---------------------------------------------------------------- calculation

def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))


def _occlusion(r, d, rhat, v, radius, soft):
    """How much a sphere at v hides the point at r (both relative to the camera).

    Smooth version of "the line of sight passes through the sphere". Returns
    lam in [0, 1], dlam/dr, dlam/dv.
    """

    along = v @ rhat
    side = v - along * rhat                       # perpendicular offset from the line
    scale = max(radius, 1e-6)

    x1 = (1.0 - side @ side / scale ** 2) / soft  # passes through the sphere
    x2 = along / (scale * soft)                   # in front of the camera
    x3 = (d - along) / (scale * soft)             # nearer than the POI

    s1, s2, s3 = _sigmoid(x1), _sigmoid(x2), _sigmoid(x3)
    lam = s1 * s2 * s3

    g1, g2, g3 = lam * (1 - s1), lam * (1 - s2), lam * (1 - s3)

    dalong_dv, dalong_dr = rhat, side / d
    dside2_dv, dside2_dr = 2.0 * side, -2.0 * along * side / d

    dv = (g1 * -dside2_dv / (scale ** 2 * soft)
          + (g2 - g3) * dalong_dv / (scale * soft))
    dr = (g1 * -dside2_dr / (scale ** 2 * soft)
          + (g2 - g3) * dalong_dr / (scale * soft)
          + g3 * rhat / (scale * soft))

    return lam, dr, dv


def _project(cam, rot, r):
    """Pixel of a point, for a camera looking along its +X (Gazebo convention)."""

    if not cam.width or not np.allclose(cam.axis, [1, 0, 0]):
        return np.array([np.nan, np.nan])
    x, y, z = rot.T @ r
    if x <= 1e-9:
        return np.array([np.nan, np.nan])
    f = 0.5 * cam.width / np.tan(0.5 * cam.fov)
    return np.array([0.5 * cam.width - f * y / x, 0.5 * cam.height - f * z / x])


def _aim_error(a, u, theta):
    """Rotation still needed to aim at the unit direction u (camera frame).

    Returns the error e (|e| = theta, perpendicular to the optical axis a) and
    de/du. Smooth through theta = 0, unlike theta itself.
    """
    cos, sin = np.cos(theta), np.sin(theta)
    if theta < 1e-3:
        g, dg = 1.0 + theta ** 2 / 6.0, -1.0 / 3.0
    else:
        sin = max(sin, 1e-6)
        g, dg = theta / sin, -(sin - theta * cos) / sin ** 3
    side = u - cos * a
    return g * side, g * (np.eye(3) - np.outer(a, a)) + dg * np.outer(side, a)


def _pair_mask(pairs, pois, cameras):

    if not pairs:
        return np.ones((len(pois), len(cameras)), bool)

    mask = np.zeros((len(pois), len(cameras)), bool)
    for pair in pairs:
        p, c = (s.strip() for s in pair.split(":"))
        if p in pois and c in cameras:
            mask[pois.index(p), cameras.index(c)] = True
    return mask


def evaluate(model, q, joints, cameras, pois, obstacles=(), config=None):
    """Build S, S_vec, J_S and the combined score at joint positions q (a dict)."""

    cfg = config or Config()

    if not cameras or not pois:
        raise ValueError("need at least one camera and one POI")

    score = SCORES[cfg.score]
    m, n_cam, n = len(pois), len(cameras), len(joints)

    S = np.zeros((m, n_cam))
    theta = np.zeros((m, n_cam))
    J = np.zeros((m, n_cam, n))
    blocked = np.zeros((m, n_cam))
    penalty = np.zeros((m, n_cam))
    pixels = np.full((m, n_cam, 2), np.nan)
    in_view = np.zeros((m, n_cam), bool)
    aim = np.zeros((m, n_cam, 3))
    J_aim = np.zeros((m, n_cam, 3, n))
    J_block = np.zeros((m, n_cam, n))

    points = [p.locate(model, q, joints) for p in pois]
    things = [(o, *o.locate(model, q, joints)) for o in obstacles]

    for c, cam in enumerate(cameras):

        t, jac = model.pose_and_jacobian(cam.link, q, joints, cam.offset)
        rot, pc, jv, jw = t[:3, :3], t[:3, 3], jac[:3], jac[3:]
        a = rot @ cam.axis

        for i, (pp, jp) in enumerate(points):

            r = pp - pc
            d = np.linalg.norm(r)
            if d < 1e-8:
                raise ValueError(f"{cam.name} is exactly at {pois[i].name}")
            rhat = r / d

            # theta from atan2: accurate near 0 and pi, where arccos is not.
            cross = np.cross(a, rhat)
            cos, sin = a @ rhat, np.linalg.norm(cross)
            theta[i, c] = np.arctan2(sin, cos)

            value, slope = score(theta[i, c], cam.fov)

            # d(cos theta) = (a - cos rhat)/d . dr + (a x rhat) . dw   and
            # dS = slope dtheta = -slope / sin(theta) d(cos theta)
            least = np.sin(AIM_GUARD) if cfg.score in PEAKED else 1e-9
            k = -slope / max(sin, least)
            S[i, c] = value
            J[i, c] = (k * (a - cos * rhat) / d) @ (jp - jv) + (k * cross) @ jw

            # The same direction seen from the camera, and how it moves.
            du = rot.T @ ((np.eye(3) - np.outer(rhat, rhat)) / d @ (jp - jv)
                          + skew(rhat) @ jw)
            aim[i, c], de_du = _aim_error(cam.axis, rot.T @ rhat, theta[i, c])
            J_aim[i, c] = de_du @ du

            for o, po, jo in things:
                lam, dr, dv = _occlusion(r, d, rhat, po - pc, o.radius,
                                         cfg.occlusion_softness)
                blocked[i, c] = max(blocked[i, c], lam)
                penalty[i, c] += lam
                slope = cfg.occlusion_weight * (dr @ (jp - jv) + dv @ (jo - jv))
                S[i, c] -= cfg.occlusion_weight * lam
                J[i, c] -= slope
                J_block[i, c] += slope

            pixels[i, c] = _project(cam, rot, r)
            if np.isfinite(pixels[i, c]).all():
                u, v = pixels[i, c]
                inside = 0 <= u <= cam.width and 0 <= v <= cam.height
            else:
                inside = theta[i, c] <= 0.5 * cam.fov and not cam.width
            in_view[i, c] = inside and blocked[i, c] < 0.5

    poi_names = [p.name for p in pois]
    cam_names = [c.name for c in cameras]
    mask = _pair_mask(cfg.pairs, poi_names, cam_names)

    rows, S_vec, J_S, row_max, value, grad, weights, value_max = combine(
        S, J, mask, cfg, poi_names, cam_names)

    return Result(poi_names, cam_names, list(joints), S, theta, J, mask, blocked,
                  penalty, pixels, in_view, aim, J_aim, J_block, rows, S_vec, J_S, weights,
                  value, grad, value_max)


def combine(S, J, mask, cfg, poi_names, cam_names):
    """From the matrix to S_vec and J_S, and on to the single score."""

    if cfg.group_by == "poi":
        rows, scores, grads, use = poi_names, S, J, mask
        inner, outer = cfg.camera_reduce, cfg.poi_reduce
    else:
        rows, scores, grads, use = cam_names, S.T, J.transpose(1, 0, 2), mask.T
        inner, outer = cfg.poi_reduce, cfg.camera_reduce

    keep = [i for i in range(len(rows)) if use[i].any()]
    if not keep:
        raise ValueError(f"none of the pairs {list(cfg.pairs)} match a POI and a camera")

    S_vec, J_S, row_max = [], [], []
    for i in keep:
        v, g, _ = reduce_scores(scores[i], grads[i], inner, cfg.sharpness, use[i])
        S_vec.append(v)
        J_S.append(g)
        row_max.append(float(use[i].sum()) if inner == "sum" else 1.0)

    S_vec, J_S = np.array(S_vec), np.array(J_S)
    value, grad, weights = reduce_scores(S_vec, J_S, outer, cfg.sharpness)
    value_max = {"sum": sum, "mean": lambda x: sum(x) / len(x),
                 "min": min, "max": max}[outer](row_max)

    return ([rows[i] for i in keep], S_vec, J_S, row_max, value, grad, weights,
            float(value_max))


class LocalModel:
    """Predicts the combined score after a small joint step dq.

    Each pair's aim error is taken as linear in dq, e + E dq; the score function
    and the reductions are then applied exactly as in evaluate().
    """

    SOFT = np.deg2rad(0.05)             # rounds the very tip of the linear score

    def __init__(self, aim, J_aim, penalty, J_penalty, fov, mask, config):
        self.aim, self.J_aim = np.asarray(aim, float), np.asarray(J_aim, float)
        self.penalty = np.asarray(penalty, float)
        self.J_penalty = np.asarray(J_penalty, float)
        self.fov, self.mask, self.cfg = np.asarray(fov, float), np.asarray(mask, bool), config
        self.names = ([str(i) for i in range(self.mask.shape[0])],
                      [str(i) for i in range(self.mask.shape[1])])

    @classmethod
    def from_result(cls, r, cameras, config):
        return cls(r.aim, r.J_aim, config.occlusion_weight * r.penalty, r.J_block,
                   [c.fov for c in cameras], r.mask, config)

    def pick(self, columns):
        """The same model for a subset of the joints."""
        return LocalModel(self.aim, self.J_aim[..., columns], self.penalty,
                          self.J_penalty[..., columns], self.fov, self.mask, self.cfg)

    def __call__(self, dq):
        """Predicted score and its gradient after the step dq."""
        e = self.aim + self.J_aim @ dq
        theta = np.sqrt((e ** 2).sum(axis=-1) + self.SOFT ** 2)
        s, slope = SCORES[self.cfg.score](theta, self.fov)
        S = s - self.penalty - self.J_penalty @ dq
        J = (np.einsum("pck,pckj->pcj", e, self.J_aim) * (slope / theta)[..., None]
             - self.J_penalty)
        out = combine(S, J, self.mask, self.cfg, *self.names)
        return out[4], out[5]


def finite_difference_error(model, q, joints, cameras, pois, obstacles=(),
                            config=None, h=1e-5):
    """Largest difference between the analytic gradient and a numerical one.

    This is the check that finds a wrong Jacobian. Returns None where it does
    not apply: a camera within the aim guard, where the gradient is faded.
    """

    here = evaluate(model, q, joints, cameras, pois, obstacles, config)
    near = (here.theta < 1.1 * AIM_GUARD) | (here.theta > np.pi - 1.1 * AIM_GUARD)
    if (near & here.mask).any() and (config or Config()).score in PEAKED:
        return None

    worst = 0.0
    for i, name in enumerate(joints):
        up, down = dict(q), dict(q)
        up[name] += h
        down[name] -= h
        a = evaluate(model, up, joints, cameras, pois, obstacles, config)
        b = evaluate(model, down, joints, cameras, pois, obstacles, config)
        num = (a.S_vec - b.S_vec) / (2 * h)
        worst = max(worst, np.abs(num - here.J_S[:, i]).max(),
                    abs((a.value - b.value) / (2 * h) - here.grad[i]))
    return float(worst)
