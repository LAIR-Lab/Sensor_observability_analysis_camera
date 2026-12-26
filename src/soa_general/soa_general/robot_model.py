"""Robot model read straight from the URDF text (no ROS, no Robotics Toolbox).

Gives link poses and geometric Jacobians for any joint axis, tilted or not,
and finds the cameras and coloured spheres described in the URDF.

Everything is expressed in the URDF's root link frame.
"""

from dataclasses import dataclass, field
import xml.etree.ElementTree as ET

import numpy as np

MOVABLE = ("revolute", "continuous", "prismatic")


# ---------------------------------------------------------------- transforms

def skew(v):
    return np.array([
        [0.0, -v[2], v[1]],
        [v[2], 0.0, -v[0]],
        [-v[1], v[0], 0.0],
    ])


def rpy_to_matrix(r, p, y):
    cr, sr, cp, sp, cy, sy = (np.cos(r), np.sin(r), np.cos(p),
                              np.sin(p), np.cos(y), np.sin(y))
    return np.array([
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ])


def quat_to_matrix(x, y, z, w):
    n = np.sqrt(x * x + y * y + z * z + w * w)
    if n < 1e-12:
        raise ValueError("degenerate quaternion")
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def axis_angle_to_matrix(axis, angle):
    """Rotation by `angle` about the UNIT vector `axis` (Rodrigues)."""
    k = skew(axis)
    return np.eye(3) + np.sin(angle) * k + (1.0 - np.cos(angle)) * (k @ k)


def make_transform(rot=None, pos=None):
    t = np.eye(4)
    if rot is not None:
        t[:3, :3] = rot
    if pos is not None:
        t[:3, 3] = pos
    return t


def _floats(text, default):
    return np.array([float(v) for v in text.split()]) if text else np.array(default, float)


# --------------------------------------------------------------- description

@dataclass
class Joint:
    name: str
    type: str
    parent: str
    child: str
    origin: np.ndarray
    axis: np.ndarray
    lower: float = -np.inf
    upper: float = np.inf
    mimic: tuple = None          # (source joint, multiplier, offset)


@dataclass
class CameraInfo:
    link: str
    fov: float                   # horizontal field of view [rad]
    width: int = 0
    height: int = 0
    offset: np.ndarray = field(default_factory=lambda: np.eye(4))


@dataclass
class SphereInfo:
    link: str
    radius: float
    rgb: tuple
    offset: np.ndarray           # centre in the link frame


class RobotModel:

    def __init__(self, urdf_text):

        root = ET.fromstring(urdf_text)

        self.name = root.get("name", "")
        self.links = [e.get("name") for e in root.findall("link")]
        self.joints = {}
        self.parent_joint = {}

        for e in root.findall("joint"):
            joint = self._read_joint(e)
            self.joints[joint.name] = joint
            self.parent_joint[joint.child] = joint

        roots = [n for n in self.links if n not in self.parent_joint]
        if len(roots) != 1:
            raise ValueError(f"URDF must have exactly one root link, found {roots}")
        self.root = roots[0]

        # Joints that can be commanded, in URDF order.
        self.movable = [j.name for j in self.joints.values()
                        if j.type in MOVABLE and j.mimic is None]

        self.cameras = self._read_cameras(root)
        self.spheres = self._read_spheres(root)
        self.far_points = self._read_far_points(root)
        self._chains = {}

    # ----------------------------------------------------------- URDF parsing

    @staticmethod
    def _read_origin(e):
        o = e.find("origin") if e is not None else None
        if o is None:
            return np.eye(4)
        return make_transform(rpy_to_matrix(*_floats(o.get("rpy"), [0, 0, 0])),
                              _floats(o.get("xyz"), [0, 0, 0]))

    def _read_joint(self, e):

        a = e.find("axis")
        axis = _floats(a.get("xyz") if a is not None else None, [1, 0, 0])
        norm = np.linalg.norm(axis)

        if e.get("type") in MOVABLE and norm < 1e-9:
            raise ValueError(f"joint {e.get('name')} has a zero axis")

        lower, upper = -np.inf, np.inf
        limit = e.find("limit")
        if limit is not None and e.get("type") in ("revolute", "prismatic"):
            lower = float(limit.get("lower", 0.0))
            upper = float(limit.get("upper", 0.0))

        mimic = None
        m = e.find("mimic")
        if m is not None:
            mimic = (m.get("joint"), float(m.get("multiplier", 1.0)),
                     float(m.get("offset", 0.0)))

        return Joint(e.get("name"), e.get("type"), e.find("parent").get("link"),
                     e.find("child").get("link"), self._read_origin(e),
                     axis / norm if norm > 1e-9 else axis, lower, upper, mimic)

    @staticmethod
    def _read_cameras(root):
        """Every Gazebo camera sensor: <gazebo reference="link"><sensor type="camera">."""

        found = {}

        for g in root.findall("gazebo"):
            for s in g.findall("sensor"):

                cam = s.find("camera")
                if "camera" not in s.get("type", "") or cam is None:
                    continue

                pose = _floats(s.findtext("pose"), [0] * 6)
                size = cam.find("image")

                found[g.get("reference")] = CameraInfo(
                    link=g.get("reference"),
                    fov=float(cam.findtext("horizontal_fov", "1.047")),
                    width=int(size.findtext("width", "0")) if size is not None else 0,
                    height=int(size.findtext("height", "0")) if size is not None else 0,
                    offset=make_transform(rpy_to_matrix(*pose[3:]), pose[:3]),
                )

        return found

    def _read_spheres(self, root):
        """Every link whose visual is a sphere, with its colour."""

        def colour(material):
            c = material.find("color") if material is not None else None
            return tuple(_floats(c.get("rgba"), [])[:3]) if c is not None else None

        shared = {m.get("name"): colour(m) for m in root.findall("material")}
        found = {}

        for link in root.findall("link"):
            for v in link.findall("visual"):

                sphere = v.find("geometry/sphere")
                if sphere is None:
                    continue

                m = v.find("material")
                rgb = colour(m) or (shared.get(m.get("name")) if m is not None else None)
                found[link.get("name")] = SphereInfo(
                    link.get("name"), float(sphere.get("radius")),
                    rgb or (0.5, 0.5, 0.5), self._read_origin(v))
                break

        return found

    def _read_far_points(self, root):
        """Rough far end of each link: twice its centre of mass from the link frame."""
        found = {}
        for link in root.findall("link"):
            if link.find("inertial") is not None:
                found[link.get("name")] = 2.0 * self._read_origin(link.find("inertial"))[:3, 3]
        return found

    # ------------------------------------------------------------- kinematics

    def chain(self, link):
        """Joints from the root to `link`, in order."""

        if link not in self._chains:

            if link != self.root and link not in self.parent_joint:
                raise KeyError(f"'{link}' is not a link in the URDF")

            path, at = [], link
            while at != self.root:
                joint = self.parent_joint[at]
                path.append(joint)
                at = joint.parent

            self._chains[link] = path[::-1]

        return self._chains[link]

    def moving_joints(self, link):
        """Names of the commandable joints that move `link`."""

        names = []
        for j in self.chain(link):
            source = j.mimic[0] if j.mimic else j.name
            if j.type in MOVABLE and source not in names:
                names.append(source)
        return names

    def pose_and_jacobian(self, link, q, joints, offset=None):
        """Pose of `link` (4x4) and its 6xN geometric Jacobian [v; w].

        q       dict joint name -> position; must hold every joint on the chain
        joints  names giving the Jacobian's columns, in order
        offset  optional fixed 4x4 transform applied after the link frame
        """

        t = np.eye(4)
        moving = []                       # (column, gain, type, axis, point)
        column = {n: i for i, n in enumerate(joints)}

        for j in self.chain(link):

            t = t @ j.origin

            if j.type == "fixed":
                continue
            if j.type not in MOVABLE:
                raise ValueError(f"joint type '{j.type}' ({j.name}) is not supported")

            source, gain, shift = j.mimic if j.mimic else (j.name, 1.0, 0.0)
            value = gain * q[source] + shift
            axis = t[:3, :3] @ j.axis

            if source in column:
                moving.append((column[source], gain, j.type, axis, t[:3, 3].copy()))

            if j.type == "prismatic":
                t = t @ make_transform(pos=j.axis * value)
            else:
                t = t @ make_transform(axis_angle_to_matrix(j.axis, value))

        if offset is not None:
            t = t @ offset

        jac = np.zeros((6, len(joints)))

        for col, gain, kind, axis, point in moving:
            if kind == "prismatic":
                jac[:3, col] += gain * axis
            else:
                jac[:3, col] += gain * np.cross(axis, t[:3, 3] - point)
                jac[3:, col] += gain * axis

        return t, jac

    def limits(self, joints):
        return (np.array([self.joints[n].lower for n in joints]),
                np.array([self.joints[n].upper for n in joints]))


def is_red(rgb):
    return rgb[0] >= 0.5 and max(rgb[1], rgb[2]) <= 0.35 * rgb[0]


def is_black(rgb):
    return max(rgb) <= 0.15
