"""General SOA Jacobian node.

Reads the robot from /robot_description, finds the cameras (columns) and the
red spheres (rows) by itself, and publishes the S matrix, S_vec and J_S of the
whiteboard picture. Spheres that appear or disappear change the matrix while the
node runs.

It checks itself: the camera poses of its robot model must agree with TF, and
its gradient must agree with a numerical one. If not, it says so in /soa/state
and the controller does not move.
"""

import json
import re
import time

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from rcl_interfaces.msg import SetParametersResult
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64, Float64MultiArray, MultiArrayDimension, String
from tf2_ros import Buffer, TransformException, TransformListener
import yaml

from soa_general import soa_core as core
from soa_general.robot_model import RobotModel, is_black, is_red, quat_to_matrix
from soa_general.run import run

# [''] means "find them automatically" (ROS cannot store an empty list).
PARAMETERS = {
    "cameras": [""],                    # camera links; '' = every camera in the URDF
    "pois": [""],                       # links or TF frames; '' = red spheres
    "joints": [""],                     # columns of J_S; '' = every movable joint,
                                        # except those that only move a sphere
    "pairs": [""],                      # 'poi:camera'; '' = every camera sees every POI
    "poi_pattern": "red_sphere.*",      # TF frames that count as POIs
    "obstacle_pattern": "black_sphere.*",
    "find_by_colour": True,             # also take red / black spheres in the URDF
    "score": "linear",                  # linear, cosine, gaussian
    "camera_reduce": "sum",             # sum (the picture), mean, min, max
    "poi_reduce": "min",
    "group_by": "poi",                  # poi (the picture) or camera
    "sharpness": 20.0,
    "occlusion_weight": 1.0,
    "poi_radius": 0.02,                 # for POIs known only from TF
    "obstacle_radius": 0.05,            # for obstacles known only from TF
    "default_fov": 1.047,               # for camera links without a sensor in the URDF
    "optical_axis": [1.0, 0.0, 0.0],
    "rate": 50.0,
    "tf_timeout": 1.0,                  # a moving frame silent for this long is gone
    "log_period": 2.0,                  # print the matrix at most this often [s]
}

CHECK_PERIOD = 2.0
MAX_POSITION_ERROR = 0.002              # m, robot model against TF
MAX_ANGLE_ERROR = np.deg2rad(0.5)
MAX_GRADIENT_ERROR = 1e-3
UNCHECKED = "first self-check not done yet (the arm must be still)"


def natural(name):
    """Sort key that puts red_sphere_2 before red_sphere_10."""
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", name)]


class SoaJacobianNode(Node):

    def __init__(self):

        super().__init__("soa_jacobian")

        for name, default in PARAMETERS.items():
            self.declare_parameter(name, default)
        self.add_on_set_parameters_callback(self.on_parameters)

        self.model = None
        self.q = {}
        self.q_seq = 0                  # counts /joint_states messages
        self.cameras, self.pois, self.obstacles, self.joints = [], [], [], []
        self.tf_points = {}             # TF frame -> [last stamp, when it changed]
        self.waiting = "/robot_description"
        self.problem = UNCHECKED        # why the controller must not move, or ""
        self.seq = 0
        self.dirty = True               # parameters or robot changed
        self.next_check = 0.0
        self.still_q, self.still_since = None, 0.0
        self.last_scene, self.last_log, self.last_wait = None, 0.0, (None, 0.0)
        self.printed = None             # what the last printed table showed

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(String, "/robot_description", self.on_robot, latched)
        self.create_subscription(JointState, "/joint_states", self.on_joints,
                                 qos_profile_sensor_data)

        # Everything the controller needs, in one message, so it always fits together.
        self.state_pub = self.create_publisher(String, "/soa/state", 10)

        # The matrices of the picture, for plots and for the older controllers.
        self.pubs = {name: self.create_publisher(kind, f"/soa/{name}", 10) for name, kind in {
            "S_matrix": Float64MultiArray, "theta_matrix": Float64MultiArray,
            "S_vec": Float64MultiArray, "J_S": Float64MultiArray,
            "value": Float64, "value_2": Float64, "jacobian": Float64MultiArray}.items()}

        self.read_config()
        self.create_timer(1.0 / self.param("rate"), self.update)
        self.create_timer(0.5, self.find_scene)

    # ------------------------------------------------------------- parameters

    def param(self, name):
        value = self.get_parameter(name).value
        if isinstance(PARAMETERS[name], list) and isinstance(PARAMETERS[name][0], str):
            return [v for v in value if v]
        return value

    @staticmethod
    def make_config(get):
        return core.Config(
            score=get("score"), camera_reduce=get("camera_reduce"),
            poi_reduce=get("poi_reduce"), group_by=get("group_by"),
            sharpness=float(get("sharpness")), pairs=tuple(get("pairs")),
            occlusion_weight=float(get("occlusion_weight")))

    def on_parameters(self, changes):
        """Accept a change only if the new settings make sense."""

        new = {p.name: p.value for p in changes}

        def get(name):
            value = new.get(name, self.get_parameter(name).value)
            return [v for v in value if v] if name == "pairs" else value

        try:
            self.make_config(get)
            re.compile(get("poi_pattern"))
            re.compile(get("obstacle_pattern"))
            if len(get("optical_axis")) != 3 or np.linalg.norm(get("optical_axis")) < 1e-6:
                raise ValueError("optical_axis must be a direction with 3 numbers")
            for name in ("rate", "tf_timeout", "poi_radius", "obstacle_radius", "default_fov"):
                if get(name) <= 0:
                    raise ValueError(f"{name} must be positive")
        except (ValueError, TypeError, re.error) as error:
            return SetParametersResult(successful=False, reason=str(error))

        self.dirty = True
        return SetParametersResult(successful=True)

    def read_config(self):
        self.config = self.make_config(self.param)
        self.dirty = False

    # ------------------------------------------------------------------ input

    def on_robot(self, msg):
        try:
            self.model = RobotModel(msg.data)
        except Exception as error:              # a broken URDF must not kill the node
            self.get_logger().error(f"cannot read /robot_description: {error}")
            return
        self.get_logger().info(
            f"robot '{self.model.name}': {len(self.model.movable)} movable joints, "
            f"cameras {list(self.model.cameras) or 'none'}")
        self.next_check, self.problem = 0.0, UNCHECKED
        self.find_scene()

    def on_joints(self, msg):
        self.q.update(zip(msg.name, msg.position))
        self.q_seq += 1

    # ------------------------------------------------------------------ scene

    def tf_frames(self):
        try:
            frames = yaml.safe_load(self.tf_buffer.all_frames_as_yaml())
        except yaml.YAMLError:
            return []
        return list(frames) if isinstance(frames, dict) else []

    def tf_position(self, frame):
        """Position of a TF frame in the root frame, or None if missing or silent."""

        try:
            tf = self.tf_buffer.lookup_transform(self.model.root, frame, rclpy.time.Time())
        except TransformException:
            return None

        # Judge silence by whether the stamp still changes: that works with
        # wall time and simulation time alike. Static frames have stamp 0.
        stamp = (tf.header.stamp.sec, tf.header.stamp.nanosec)
        now = time.monotonic()
        seen = self.tf_points.setdefault(frame, [stamp, now])
        if stamp != seen[0]:
            self.tf_points[frame] = [stamp, now]
        elif stamp != (0, 0) and now - seen[1] > self.param("tf_timeout"):
            return None

        t = tf.transform.translation
        return np.array([t.x, t.y, t.z])

    def make_point(self, name, radius="obstacle_radius"):
        """A POI or obstacle from the URDF if it is there, else from TF."""

        if name in self.model.links:
            s = self.model.spheres.get(name)
            return core.Point(name, link=name, offset=s.offset if s else None,
                              radius=s.radius if s else self.param(radius))

        position = self.tf_position(name)
        if position is None:
            return None
        return core.Point(name, position=position, radius=self.param(radius))

    def find_scene(self):
        """Look for cameras, POIs and obstacles. Runs twice a second."""

        if self.model is None:
            return
        if self.dirty:
            self.read_config()

        model, axis = self.model, np.array(self.param("optical_axis"), float)
        self.waiting = ""

        # Columns of S
        names = self.param("cameras") or list(model.cameras)
        missing = [n for n in names if n not in model.links]
        if missing or not names:
            self.waiting = (f"camera links {missing} are not in the URDF" if missing
                            else "no camera in the URDF: set the 'cameras' parameter")
            return
        self.cameras = []
        for n in names:
            c = model.cameras.get(n)
            self.cameras.append(core.Camera(
                n, n, c.fov if c else self.param("default_fov"),
                axis / np.linalg.norm(axis), c.offset if c else np.eye(4),
                c.width if c else 0, c.height if c else 0))

        # Rows of S
        frames = self.tf_frames()

        def matching(pattern, colour):
            found = [n for n, s in model.spheres.items()
                     if re.fullmatch(pattern, n) or (self.param("find_by_colour")
                                                     and colour(s.rgb))]
            extra = [f for f in frames if f not in model.links and re.fullmatch(pattern, f)]
            return found + sorted(extra, key=natural)

        wanted = self.param("pois")
        points = [self.make_point(n, "poi_radius") for n in wanted
                  or matching(self.param("poi_pattern"), is_red)]
        if wanted and None in points:
            lost = [n for n, p in zip(wanted, points) if p is None]
            self.waiting = f"POIs {lost} are neither in the URDF nor in TF"
            return
        self.pois = [p for p in points if p is not None]
        if not self.pois:
            self.waiting = (f"no POI yet: no red sphere in the URDF and no TF frame "
                            f"matching '{self.param('poi_pattern')}'")
            return

        taken = {p.name for p in self.pois}
        self.obstacles = [p for p in (
            self.make_point(n) for n in matching(self.param("obstacle_pattern"), is_black)
            if n not in taken) if p is not None]

        # Columns of J_S
        joints = self.param("joints")
        if not joints:
            by_camera = {j for c in self.cameras for j in model.moving_joints(c.link)}
            by_sphere = {j for p in self.pois + self.obstacles if p.link
                         for j in model.moving_joints(p.link)}
            joints = [j for j in model.movable if j in by_camera or j not in by_sphere]
        unknown = [j for j in joints if j not in model.movable]
        if unknown:
            self.waiting = f"joints {unknown} are not movable joints in the URDF"
            return
        self.joints = list(joints)

    # ------------------------------------------------------------- self-check

    def is_still(self):
        """Tell whether the cameras are at rest. A sphere may keep moving."""
        used = {j for c in self.cameras for j in self.model.moving_joints(c.link)}
        q = np.array([self.q[j] for j in sorted(used)])
        now = time.monotonic()
        if self.still_q is None or len(q) != len(self.still_q) \
                or np.abs(q - self.still_q).max(initial=0.0) > 1e-4:
            self.still_q, self.still_since = q, now
        return now - self.still_since > 0.4

    def self_check(self):

        now = time.monotonic()
        if not self.is_still() or now < self.next_check:
            return
        self.next_check = now + CHECK_PERIOD
        problems = []

        for cam in self.cameras:
            try:
                tf = self.tf_buffer.lookup_transform(self.model.root, cam.link,
                                                     rclpy.time.Time()).transform
            except TransformException:
                self.get_logger().warn(f"no TF for {cam.link}: cannot check the robot model "
                                       "against it", throttle_duration_sec=30.0)
                continue
            mine = self.model.pose_and_jacobian(cam.link, self.q, self.joints)[0]
            rot = quat_to_matrix(tf.rotation.x, tf.rotation.y, tf.rotation.z, tf.rotation.w)
            shift = np.linalg.norm(mine[:3, 3] - [tf.translation.x, tf.translation.y,
                                                  tf.translation.z])
            turn = np.arccos(np.clip((np.trace(mine[:3, :3].T @ rot) - 1) / 2, -1, 1))
            if shift > MAX_POSITION_ERROR or turn > MAX_ANGLE_ERROR:
                problems.append(f"{cam.link} is {1000 * shift:.1f} mm and "
                                f"{np.degrees(turn):.1f} deg away from TF")

        error = core.finite_difference_error(self.model, self.q, self.joints, self.cameras,
                                             self.pois, self.obstacles, self.config)
        if error is not None and error > MAX_GRADIENT_ERROR:
            problems.append(f"the gradient differs from a numerical one by {error:.3g}")

        if self.count_publishers("/soa/value") > 1:
            self.get_logger().warn("another node also publishes /soa/value: stop the old "
                                   "Jacobian node", throttle_duration_sec=10.0)

        problem = "; ".join(problems)
        if problem and problem != self.problem:
            self.get_logger().error(f"SELF-CHECK FAILED: {problem}")
        elif self.problem and not problem:
            self.get_logger().info("self-check passed: the robot model agrees with TF and "
                                   "the gradient with a numerical one")
        self.problem = problem

    # ----------------------------------------------------------------- output

    def update(self):

        waiting = self.waiting

        if not waiting:
            chains = [c.link for c in self.cameras] + [
                p.link for p in self.pois + self.obstacles if p.link]
            lost = {j for link in chains for j in self.model.moving_joints(link)} - set(self.q)
            if lost:
                waiting = f"/joint_states has no {sorted(lost)}"

        if waiting:
            old, when = self.last_wait
            if waiting != old or time.monotonic() - when > 10.0:
                self.get_logger().info(f"waiting: {waiting}")
                self.last_wait = (waiting, time.monotonic())
            return
        self.last_wait = (None, 0.0)

        # Moving spheres: refresh their positions every tick.
        for p in self.pois + self.obstacles:
            if p.link is None:
                position = self.tf_position(p.name)
                if position is None:
                    self.find_scene()       # it is gone: rebuild the matrix
                    return
                p.position = position

        q = dict(self.q)
        for j in self.joints:
            q.setdefault(j, 0.0)            # a joint that moves none of the cameras

        try:
            r = core.evaluate(self.model, q, self.joints, self.cameras, self.pois,
                              self.obstacles, self.config)
            self.self_check()
        except ValueError as error:
            self.get_logger().warn(str(error), throttle_duration_sec=5.0)
            return

        self.publish(r, q)
        self.log(r)

    def publish(self, r, q):

        self.seq += 1
        cfg = self.config

        # Where the spheres are, so that the controller can keep the arm off them.
        spheres = [{"name": p.name, "radius": p.radius,
                    "at": p.locate(self.model, q, self.joints)[0].tolist(),
                    "moved_by": self.model.moving_joints(p.link) if p.link else []}
                   for p in self.pois + self.obstacles]

        self.state_pub.publish(String(data=json.dumps({
            "seq": self.seq, "healthy": not self.problem, "problem": self.problem,
            "joints": r.joints, "q": [q[j] for j in r.joints], "q_seq": self.q_seq,
            "pois": r.pois, "cameras": r.cameras, "rows": r.rows,
            "spheres": spheres,
            "S": r.S.tolist(), "theta": r.theta.tolist(), "in_view": r.in_view.tolist(),
            "S_vec": r.S_vec.tolist(), "J_S": r.J_S.tolist(),
            "row_weights": r.row_weights.tolist(),
            "value": r.value, "value_max": r.value_max, "grad": r.grad.tolist(),
            "model": {
                "aim": r.aim.tolist(), "J_aim": r.J_aim.tolist(),
                "penalty": (cfg.occlusion_weight * r.penalty).tolist(),
                "J_penalty": r.J_block.tolist(),
                "fov": [c.fov for c in self.cameras], "mask": r.mask.tolist(),
                "score": cfg.score, "camera_reduce": cfg.camera_reduce,
                "poi_reduce": cfg.poi_reduce, "group_by": cfg.group_by,
                "sharpness": cfg.sharpness},
        })))

        self.pubs["S_matrix"].publish(array(r.S, ("poi", r.pois), ("camera", r.cameras)))
        self.pubs["theta_matrix"].publish(
            array(r.theta, ("poi", r.pois), ("camera", r.cameras)))
        self.pubs["S_vec"].publish(array(r.S_vec, (cfg.group_by, r.rows)))
        self.pubs["J_S"].publish(array(r.J_S, (cfg.group_by, r.rows), ("joint", r.joints)))
        self.pubs["jacobian"].publish(array(r.grad, ("joint", r.joints)))
        self.pubs["value"].publish(Float64(data=r.value))
        self.pubs["value_2"].publish(Float64(data=float(r.S_vec.min())))

    def log(self, r):

        now = time.monotonic()
        scene = (tuple(r.pois), tuple(r.cameras), tuple(p.name for p in self.obstacles))
        if scene != self.last_scene:
            self.get_logger().info(
                f"S matrix is now {len(r.pois)} POIs x {len(r.cameras)} cameras, J_S is "
                f"{len(r.rows)} x {len(r.joints)}"
                + (f", obstacles {list(scene[2])}" if scene[2] else ""))
            self.last_scene, self.last_log, self.printed = scene, 0.0, None
        if now - self.last_log < self.param("log_period"):
            return

        # Nothing new to see: do not fill the terminal with the same table.
        new = (np.round(r.S, 3).tolist(), self.problem)
        if new == self.printed:
            return
        self.last_log, self.printed = now, new

        wide = max(map(len, r.pois + ["S matrix"])) + 2
        lines = ["", "S matrix".ljust(wide) + "".join(f"{c:>13}" for c in r.cameras)]
        for i, p in enumerate(r.pois):
            lines.append(p.ljust(wide) + "".join(
                f"{r.S[i, c]:>12.4f}{'*' if r.in_view[i, c] else ' '}"
                for c in range(len(r.cameras))))
        lines.append("(* = inside the image)")
        lines.append("S_vec  " + "  ".join(f"{n} {v:.4f}" for n, v in zip(r.rows, r.S_vec)))
        lines.append(f"score  {r.value:.4f} of {r.value_max:g}"
                     + (f"   PROBLEM: {self.problem}" if self.problem else ""))
        self.get_logger().info("\n".join(lines))


def array(values, *axes):
    """Float64MultiArray that carries its own shape and the names along each axis."""

    values = np.asarray(values, float)
    msg = Float64MultiArray(data=values.ravel().tolist())
    for k, (kind, names) in enumerate(axes):
        msg.layout.dim.append(MultiArrayDimension(
            label=f"{kind}:{','.join(names)}", size=values.shape[k],
            stride=int(np.prod(values.shape[k:]))))
    return msg


def main(args=None):
    run(SoaJacobianNode, args)


if __name__ == "__main__":
    main()
