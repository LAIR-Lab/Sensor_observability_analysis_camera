"""Spheres that you place and move with ROS parameters.

    ros2 param set /soa_spheres red_sphere   "[0.2, -0.4, 0.1]"    move it: x, y, z in m
    ros2 param set /soa_spheres red_sphere_3 "[0.0, -0.3, 0.2]"    add one more
    ros2 param set /soa_spheres red_sphere_3 "[]"                  take it away

Every sphere is a TF frame (that is where the Jacobian node finds it), a model in
Gazebo and a marker on /soa/spheres for RViz. red_sphere... is a point of interest,
black_sphere... an obstacle.

Start the robot without the spheres of its URDF, because those are fixed to it:
    ros2 launch digital_twin gazebo.launch.py spheres:=false
"""

import re
import shutil
import subprocess
import threading
import time

import numpy as np
import yaml
from geometry_msgs.msg import TransformStamped
from rcl_interfaces.msg import ParameterDescriptor, SetParametersResult
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy, QoSProfile
from std_msgs.msg import String
from tf2_ros import TransformBroadcaster
from visualization_msgs.msg import Marker, MarkerArray

from soa_general.robot_model import RobotModel
from soa_general.run import run

START = {"red_sphere": [0.2, -0.4, 0.1], "red_sphere_2": [0.1, -0.3, 0.1]}
KINDS = {"red": (0.02, (1.0, 0.0, 0.0)), "black": (0.05, (0.0, 0.0, 0.0))}  # radius, colour
NAME = re.compile(r"(red|black)_sphere\w*")

SDF = ("<sdf version='1.9'><model name='{name}'><link name='link'><gravity>false</gravity>"
       "<inertial><mass>0.01</mass><inertia><ixx>1e-5</ixx><iyy>1e-5</iyy><izz>1e-5</izz>"
       "</inertia></inertial><visual name='visual'><geometry><sphere><radius>{radius}</radius>"
       "</sphere></geometry><material><ambient>{rgb} 1</ambient><diffuse>{rgb} 1</diffuse>"
       "</material></visual></link></model></sdf>")


def read_position(value):
    """[x, y, z] as an array, or None for an empty value (no sphere)."""

    if isinstance(value, str):              # `ros2 param set` sends [0, -0.3, 0.1] as text
        value = yaml.safe_load(value)
    if value is None or len(value) == 0:
        return None
    position = np.array(value, float)
    if position.shape != (3,) or not np.isfinite(position).all():
        raise ValueError("not three numbers")
    return position


class SphereNode(Node):

    def __init__(self):

        super().__init__("soa_spheres", allow_undeclared_parameters=True)

        self.spheres = {}               # name -> position: what the parameters ask for
        self.fixed = set()              # links of the robot, which cannot be moved

        self.tf = TransformBroadcaster(self)
        self.markers = self.create_publisher(
            MarkerArray, "/soa/spheres",
            QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.create_subscription(
            String, "/robot_description", self.on_robot,
            QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))

        free = ParameterDescriptor(dynamic_typing=True)
        self.declare_parameter("frame", "world")
        self.declare_parameter("gazebo", True)
        self.add_on_set_parameters_callback(self.on_parameters)
        given = [n for n in self._parameter_overrides if NAME.fullmatch(n)]
        for name in given or START:
            self.declare_parameter(name, START.get(name), free)

        self.create_timer(0.05, self.publish_tf)
        if self.get_parameter("gazebo").value:
            threading.Thread(target=self.keep_gazebo_up_to_date, daemon=True).start()

    # ------------------------------------------------------------- parameters

    def on_parameters(self, parameters):

        spheres = dict(self.spheres)
        for p in parameters:
            if not NAME.fullmatch(p.name):
                if "sphere" in p.name:
                    return SetParametersResult(successful=False, reason=(
                        "name it red_sphere..., or black_sphere... for an obstacle"))
                continue
            if p.name in self.fixed:
                return SetParametersResult(successful=False, reason=self.why_fixed(p.name))
            try:
                position = read_position(p.value if p.type_ != Parameter.Type.NOT_SET else None)
            except (ValueError, TypeError, yaml.YAMLError):
                return SetParametersResult(successful=False, reason=(
                    'give x, y, z in metres, like "[0.2, -0.4, 0.1]", or "[]" for no sphere'))
            spheres.pop(p.name, None)
            if position is not None:
                spheres[p.name] = position
            self.get_logger().info(f"{p.name}: " + (
                "removed" if position is None else "x %.3f  y %.3f  z %.3f" % tuple(position)))

        self.spheres = spheres
        self.publish_markers()
        return SetParametersResult(successful=True)

    def on_robot(self, msg):
        self.fixed = {n for n in RobotModel(msg.data).links if NAME.fullmatch(n)}
        for name in self.fixed & set(self.spheres):
            self.get_logger().error(self.why_fixed(name))
        self.spheres = {n: p for n, p in self.spheres.items() if n not in self.fixed}
        self.publish_markers()

    def why_fixed(self, name):
        return (f"{name} is part of the robot's URDF and cannot be moved: start the robot with "
                "`ros2 launch digital_twin gazebo.launch.py spheres:=false`")

    # ----------------------------------------------------------------- output

    def publish_tf(self):
        stamp = self.get_clock().now().to_msg()
        out = []
        for name, position in self.spheres.items():
            t = TransformStamped()
            t.header.stamp, t.header.frame_id = stamp, self.get_parameter("frame").value
            t.child_frame_id = name
            v = t.transform.translation
            v.x, v.y, v.z = position.tolist()
            t.transform.rotation.w = 1.0
            out.append(t)
        if out:
            self.tf.sendTransform(out)

    def publish_markers(self):
        msg = MarkerArray(markers=[Marker(action=Marker.DELETEALL)])
        for k, (name, position) in enumerate(self.spheres.items()):
            radius, rgb = KINDS[name.split("_")[0]]
            m = Marker(ns="soa_spheres", id=k, type=Marker.SPHERE)
            m.header.frame_id = self.get_parameter("frame").value
            m.pose.position.x, m.pose.position.y, m.pose.position.z = position.tolist()
            m.pose.orientation.w = 1.0
            m.scale.x = m.scale.y = m.scale.z = 2 * radius
            m.color.r, m.color.g, m.color.b = rgb
            m.color.a = 1.0
            msg.markers.append(m)
        self.markers.publish(msg)

    # ----------------------------------------------------------------- Gazebo

    def keep_gazebo_up_to_date(self):
        """Make the models in Gazebo match self.spheres. Runs in its own thread."""

        shown, world, told = {}, None, False
        while True:
            time.sleep(0.1)
            if world is None:
                world = self.find_world()
                if world is None:
                    if not told:
                        self.get_logger().info("no Gazebo found yet: spheres are in TF and RViz")
                        told = True
                    time.sleep(2.0)
                    continue
                self.get_logger().info(f"showing the spheres in Gazebo world '{world}'")

            wanted = self.spheres
            for name in shown.keys() - wanted.keys():
                if self.gz(world, "remove", "Entity", f'name: "{name}" type: MODEL'):
                    del shown[name]
            for name, position in wanted.items():
                if name in shown and np.array_equal(shown[name], position):
                    continue
                at = "position: {x: %.6f y: %.6f z: %.6f}" % tuple(position)
                if name in shown:
                    done = self.gz(world, "set_pose", "Pose", f'name: "{name}" {at}')
                else:
                    radius, rgb = KINDS[name.split("_")[0]]
                    sdf = SDF.format(name=name, radius=radius, rgb="%g %g %g" % rgb)
                    if re.search(rf"- {name}\s", self.call("gz", "model", "--list") + "\n"):
                        # left from an earlier run
                        self.gz(world, "remove", "Entity", f'name: "{name}" type: MODEL')
                    done = self.gz(world, "create", "EntityFactory",
                                   f'sdf: "{sdf}" name: "{name}" pose: {{{at}}}')
                if done:
                    shown[name] = position

    def find_world(self):
        if shutil.which("gz") is None:
            return None
        found = re.search(r"/world/([^/\s]+)/set_pose\s", self.call("gz", "service", "-l") + "\n")
        return found.group(1) if found else None

    def gz(self, world, service, kind, request):
        return "true" in self.call(
            "gz", "service", "-s", f"/world/{world}/{service}", "--reqtype", f"gz.msgs.{kind}",
            "--reptype", "gz.msgs.Boolean", "--timeout", "2000", "--req", request)

    def call(self, *command):
        try:
            return subprocess.run(command, capture_output=True, text=True, timeout=10).stdout
        except subprocess.TimeoutExpired:
            return ""


def main(args=None):
    run(SphereNode, args)


if __name__ == "__main__":
    main()
