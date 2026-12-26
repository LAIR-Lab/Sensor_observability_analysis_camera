"""General SOA controller node.

Raises the score in /soa/state by moving the arm with small steps through a
FollowJointTrajectory action. It works for any number of joints, POIs and
cameras: all sizes and names come from the messages, joint limits and link
heights from /robot_description. It keeps the arm above the floor and away from
the spheres.

It stops by itself when no step helps any more, and starts again if a sphere
appears, disappears or moves. It holds still while the Jacobian node reports a
problem, or while two copies of either node are running.
"""

import json
import time

from control_msgs.action import FollowJointTrajectory
from control_msgs.msg import JointTrajectoryControllerState
import numpy as np
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from std_msgs.msg import String
from trajectory_msgs.msg import JointTrajectoryPoint

from soa_general.ascent import Ascent, AscentConfig, Observation
from soa_general.guard import ArmGuard
from soa_general.robot_model import RobotModel
from soa_general.run import run
from soa_general.soa_core import Config, LocalModel

PARAMETERS = {
    "controller": "/arm_controller",    # the joint trajectory controller to use
    "hold_joints": [""],                # joints that must keep still
    "strategy": "aim",                  # aim, pinv (J_S pseudo-inverse) or gradient
    "tracking": False,                  # always follow, never finish (moving spheres are
                                        # followed without this too)
    "step_start_deg": 3.0,
    "step_max_deg": 6.0,
    "step_min_deg": 0.1,
    "max_moves": 300,
    "target": 0.0,                      # stop at this score; 0 = as high as possible
    "kicks": 0,                         # random restarts after converging
    "kick_size_deg": 30.0,
    "max_speed": 0.5,                   # rad/s
    "min_move_time": 0.2,               # s
    "floor_guard": True,                # keep the arm above floor_height
    "floor_height": 0.0,                # m, in the robot's root frame
    "floor_margin": 0.02,               # m
    "sphere_guard": True,               # keep the arm away from every sphere
    "clearance": 0.05,                  # m, to the surface of the spheres
    "resume_change": 0.03,              # climb again if the score changes this much
    "dry_run": False,                   # print the first move, but do not send it
}

STATE_TIMEOUT = 1.0                     # s without /soa/state before holding still
SETTLED = 2e-4                          # rad between joint readings: the arm is at rest
SPHERE_MOVED = 0.005                # m in SPHERE_CHECK seconds: this sphere is moving
SPHERE_CHECK = 0.3
SPHERE_REST = 2.0                   # s without motion before it counts as standing still
SETTLE_READINGS = 4                     # new /joint_states needed to say so
SETTLE_LIMIT = 5.0                      # s
MAX_FAILURES = 5


class SoaControllerNode(Node):

    def __init__(self):

        super().__init__("soa_controller")

        for name, default in PARAMETERS.items():
            self.declare_parameter(name, default)

        # Fails here, with a clear message, if a setting makes no sense.
        self.config = AscentConfig(
            strategy=self.param("strategy"), tracking=self.param("tracking"),
            step_start=np.deg2rad(self.param("step_start_deg")),
            step_max=np.deg2rad(self.param("step_max_deg")),
            step_min=np.deg2rad(self.param("step_min_deg")),
            max_moves=self.param("max_moves"), target=float(self.param("target")),
            kicks=self.param("kicks"), kick_size=np.deg2rad(self.param("kick_size_deg")))
        if self.param("max_speed") <= 0 or self.param("min_move_time") <= 0:
            raise ValueError("max_speed and min_move_time must be positive")

        self.model = None
        self.commanded = []             # joints of the trajectory controller, in order
        self.state, self.state_time = None, 0.0
        self.readings = {}              # q_seq -> q, joint readings since the last move

        self.last_why = ("", 0.0)       # last printed reason for waiting
        self.phase = "waiting"          # waiting, climbing, moving, settling, done, stopped
        self.ascent = None
        self.guard = None
        self.joints = []                # joints this climb uses
        self.scene = None
        self.sent = None                # (q before, q wanted) of the running move
        self.goal_end = 0.0             # when the last move ended
        self.short = {}                 # joint -> moves in a row that fell short
        self.failures = 0               # failed moves in a row
        self.start_value = None
        self.done_value = 0.0           # score when the last climb finished
        self.places = (0.0, {})         # (time, sphere -> position) of the last check
        self.moved_at = -1e9            # when a sphere last moved

        ctrl = self.param("controller").rstrip("/")
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(String, "/robot_description", self.on_robot, latched)
        self.create_subscription(String, "/soa/state", self.on_state, 1)
        self.create_subscription(JointTrajectoryControllerState, f"{ctrl}/controller_state",
                                 self.on_controller, qos_profile_sensor_data)
        self.status_pub = self.create_publisher(String, "/soa/controller_status", 10)
        self.client = ActionClient(self, FollowJointTrajectory,
                                   f"{ctrl}/follow_joint_trajectory")

        self.create_timer(0.02, self.tick)
        self.create_timer(0.5, self.publish_status)

    def param(self, name):
        value = self.get_parameter(name).value
        return [v for v in value if v] if isinstance(PARAMETERS[name], list) else value

    # ------------------------------------------------------------------ input

    def on_robot(self, msg):
        try:
            self.model = RobotModel(msg.data)
        except Exception as error:
            self.get_logger().error(f"cannot read /robot_description: {error}")

    def on_controller(self, msg):
        self.commanded = list(msg.joint_names)

    def on_state(self, msg):
        self.state = json.loads(msg.data)
        self.state_time = time.monotonic()

        # Keep the last few joint readings; start over if the Jacobian node did.
        if self.readings and self.state["q_seq"] < max(self.readings):
            self.readings.clear()
        self.readings[self.state["q_seq"]] = [
            q for j, q in zip(self.state["joints"], self.state["q"]) if j in self.commanded]
        while len(self.readings) > 2 * SETTLE_READINGS:
            del self.readings[min(self.readings)]

        # Notice spheres that move by themselves (not carried by the arm).
        checked, before = self.places
        if self.state_time - checked >= SPHERE_CHECK:
            now = {s["name"]: np.array(s["at"]) for s in self.state["spheres"]
                   if not set(s["moved_by"]) & set(self.commanded)}
            if any(np.linalg.norm(now[k] - before[k]) > SPHERE_MOVED
                   for k in now.keys() & before.keys()):
                self.moved_at = self.state_time
            self.places = (self.state_time, now)

    # ------------------------------------------------------------- main cycle

    def why_waiting(self):
        """What is still missing before the arm may move, or ''."""

        if self.model is None:
            return "waiting for /robot_description"
        if not self.commanded:
            return f"waiting for {self.param('controller')}/controller_state"
        if self.state is None:
            return "waiting for /soa/state (is the Jacobian node running?)"
        if self.count_publishers("/soa/state") > 1:
            return "holding still: more than one Jacobian node is running"
        if self.count_publishers("/soa/controller_status") > 1:
            return "holding still: another soa_controller is running"
        if time.monotonic() - self.state_time > STATE_TIMEOUT:
            return "holding still: /soa/state has stopped"
        if not self.state["healthy"]:
            return f"holding still: the Jacobian node reports: {self.state['problem']}"
        if not self.client.server_is_ready():
            return f"waiting for {self.param('controller')}/follow_joint_trajectory"
        return ""

    def tick(self):

        if self.phase in ("moving", "stopped"):
            return

        why = self.why_waiting()
        if why:
            if why != self.last_why[0] or time.monotonic() - self.last_why[1] > 10.0:
                self.get_logger().info(why)
                self.last_why = (why, time.monotonic())
            return
        self.last_why = ("", 0.0)

        if self.phase == "settling" and not self.settled():
            return

        scene = [self.state["pois"], self.state["cameras"], self.state["rows"],
                 self.state["joints"]]
        if scene != self.scene:
            self.new_climb("start" if self.scene is None else "the spheres or cameras changed")
            self.scene = scene

        # A climb compares scores before and after a move, which means nothing while
        # a sphere moves: follow it instead, and climb again when it stands still.
        follow = self.param("tracking") or time.monotonic() - self.moved_at < SPHERE_REST
        if follow != self.config.tracking:
            self.config.tracking = follow
            self.new_climb("a sphere is moving: following it" if follow
                           else "the spheres stand still")

        if self.phase == "done":
            if abs(self.state["value"] - self.done_value) > self.param("resume_change"):
                self.new_climb("the score changed: something moved")
            else:
                return

        # A move that failed without moving the arm says nothing about the score:
        # send it again (after MAX_FAILURES in a row the controller stops).
        if self.failures and self.sent is not None:
            before, wanted = self.sent
            moved = np.abs(np.array(self.pick(self.state["q"])) - before).max()
            if moved < 0.2 * np.abs(wanted - before).max():
                self.send(wanted, "settling")
                return

        self.check_blocked()
        self.act(self.ascent.update(self.observe()))

    def settled(self):
        """Tell whether /soa/state now describes the arm at rest after its move.

        Compares different joint readings, not just different states: in a slow
        simulation many states can come from the same reading.
        """

        if self.config.tracking:
            return len(self.readings) >= 2
        if time.monotonic() - self.goal_end > SETTLE_LIMIT:
            return True

        last = [self.readings[k] for k in sorted(self.readings)[-SETTLE_READINGS:]]
        return len(last) == SETTLE_READINGS and len({len(q) for q in last}) == 1 \
            and np.ptp(last, axis=0).max() < SETTLED

    def new_climb(self, why):

        self.readings.clear()
        s = self.state
        hold = set(self.param("hold_joints"))
        self.joints = [j for j in s["joints"] if j in self.commanded and j not in hold]
        if not self.joints:
            self.stop("the Jacobian and the trajectory controller share no joints")
            return

        self.guard = ArmGuard(
            self.model, self.joints,
            self.param("floor_height") + self.param("floor_margin")
            if self.param("floor_guard") else None,
            self.param("clearance") if self.param("sphere_guard") else None)

        self.ascent = Ascent(*self.model.limits(self.joints), self.config, self.guard)
        self.start_value, self.short = s["value"], {}
        self.sent, self.phase = None, "climbing"
        self.get_logger().info(
            f"climbing ({why}): score {s['value']:.4f} of {s['value_max']:g}, "
            f"{len(s['pois'])} POIs x {len(s['cameras'])} cameras, joints {self.joints}")

    def pick(self, values):
        """Entries of a per-joint list for the joints this climb uses."""
        return [values[self.state["joints"].index(j)] for j in self.joints]

    def observe(self):

        s, m = self.state, self.state["model"]
        cols = [s["joints"].index(j) for j in self.joints]

        self.guard.rest = dict(zip(s["joints"], s["q"]))
        self.guard.spheres = [(np.array(p["at"]), p["radius"]) for p in s["spheres"]
                              if not set(p["moved_by"]) & set(self.joints)]

        config = Config(score=m["score"], camera_reduce=m["camera_reduce"],
                        poi_reduce=m["poi_reduce"], group_by=m["group_by"],
                        sharpness=m["sharpness"])
        model = LocalModel(m["aim"], m["J_aim"], m["penalty"], m["J_penalty"], m["fov"],
                           m["mask"], config).pick(cols)
        return Observation(np.array(s["q"])[cols], s["value"], np.array(s["grad"])[cols],
                           np.array(s["J_S"])[:, cols], np.array(s["row_weights"]), model)

    def check_blocked(self):
        """Notice a joint that does not follow its commands (it touches something)."""

        if self.sent is None:
            return
        before, wanted = self.sent
        asked, done = wanted - before, np.array(self.pick(self.state["q"])) - before

        for k, joint in enumerate(self.joints):
            if abs(asked[k]) < np.deg2rad(0.3):
                continue
            self.short[k] = self.short.get(k, 0) + 1 if done[k] / asked[k] < 0.2 else 0
            if self.short[k] >= 2:
                self.short[k] = 0
                self.ascent.report_blocked(k, asked[k])
                self.get_logger().warn(f"{joint} does not move {'up' if asked[k] > 0 else 'down'}"
                                       ": it may touch something. Not using that direction.")
        self.sent = None

    def act(self, action):

        s = self.state
        here = np.array(self.pick(s["q"]))

        if action.kind == "move":
            step = np.degrees(action.q - here)
            k = int(np.abs(step).argmax())
            self.get_logger().info(
                f"move {self.ascent.moves:3d}  score {s['value']:+.4f}  {action.message:<42} "
                f"next: {self.joints[k]} {step[k]:+.2f} deg")
            if self.param("dry_run"):
                self.stop(f"dry run: would move to {np.round(action.q, 4).tolist()}")
                return
            self.send(action.q, "settling")

        elif action.kind == "hold":
            self.phase = "climbing"

        elif action.kind == "fault":
            self.stop(action.message)

        else:
            best = self.ascent.best
            self.done_value = best.value
            self.get_logger().info(
                f"DONE after {self.ascent.moves} moves, {action.message}. "
                f"Score {self.start_value:.4f} -> {best.value:.4f} "
                f"({100 * best.value / s['value_max']:.0f}% of {s['value_max']:g})")
            if np.abs(here - best.q).max() > SETTLED:
                self.send(best.q, "done")
            else:
                self.phase = "done"

    def stop(self, why):
        self.phase = "stopped"
        self.get_logger().error(f"STOPPED: {why}")
        self.publish_status()

    # ----------------------------------------------------------------- motion

    def send(self, target, then):
        """Send one move; `then` is the phase after it has ended."""

        here = np.array(self.pick(self.state["q"]))
        self.sent = (here, target)
        self.phase = "moving"

        # The controller wants all of its joints: the others stay where they are.
        full = dict(zip(self.state["joints"], self.state["q"]))
        full.update(zip(self.joints, target.tolist()))
        missing = [j for j in self.commanded if j not in full]
        if missing:
            self.stop(f"no position known for {missing}; add them to the Jacobian "
                      "node's 'joints'")
            return

        seconds = max(self.param("min_move_time"),
                      np.abs(target - here).max() / self.param("max_speed"))
        point = JointTrajectoryPoint(positions=[float(full[j]) for j in self.commanded])
        point.time_from_start.sec = int(seconds)
        point.time_from_start.nanosec = int((seconds % 1.0) * 1e9)

        # The header stamp stays zero, which means "start now".
        goal = FollowJointTrajectory.Goal()
        goal.trajectory.joint_names = self.commanded
        goal.trajectory.points = [point]

        self.client.send_goal_async(goal).add_done_callback(
            lambda future: self.on_answer(future, then))

    def on_answer(self, future, then):
        handle = future.result()
        if not handle.accepted:
            self.after_move(then, "the trajectory controller rejected the move")
            return
        handle.get_result_async().add_done_callback(
            lambda f: self.on_result(f.result().result, then))

    def on_result(self, result, then):
        ok = result.error_code == FollowJointTrajectory.Result.SUCCESSFUL
        self.after_move(then, "" if ok else f"the move ended with error {result.error_code} "
                                            f"{result.error_string}")

    def after_move(self, then, error):
        self.failures = self.failures + 1 if error else 0
        if error:
            self.get_logger().warn(error)
        if self.failures >= MAX_FAILURES:
            self.stop(f"{self.failures} moves failed in a row")
            return
        self.goal_end = time.monotonic()
        self.readings.clear()
        self.phase = then

    # ----------------------------------------------------------------- status

    def publish_status(self):

        s, a = self.state, self.ascent
        self.status_pub.publish(String(data=json.dumps({
            "phase": self.phase, "waiting_for": self.why_waiting(),
            "moves": a.moves if a else 0,
            "score": s["value"] if s else None,
            "score_max": s["value_max"] if s else None,
            "best": a.best.value if a and a.best else None,
            "start": self.start_value,
            "joints": self.joints,
            "q": self.pick(s["q"]) if s and self.joints and
            set(self.joints) <= set(s["joints"]) else None})))


def main(args=None):
    run(SoaControllerNode, args)


if __name__ == "__main__":
    main()
