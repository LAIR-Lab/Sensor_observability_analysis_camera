# soa_general

One Jacobian node and one controller node for any number of cameras and spheres.
Both read the robot from `/robot_description`, so nothing about the arm, the cameras or
the spheres is written in the code.

## Run it

```bash
cd ~/<ros2_ws>
colcon build --packages-select soa_general
source install/setup.bash

# stop the old Jacobian node first, then with the simulation running:
ros2 launch soa_general soa.launch.py controller:=false   # look at the matrices, nothing moves
ros2 launch soa_general soa.launch.py                     # both nodes: the arm moves
```

It needs `numpy`, `scipy` and `pyyaml`. It does not use Robotics Toolbox.

## The matrices

With 2 red spheres and the cameras `camera_2` and `camera_3` it builds exactly the picture:

|                | camera_2 | camera_3 | S_p   |
|----------------|----------|----------|-------|
| `red_sphere`   | cam2->P1 | cam3->P1 | sum   |
| `red_sphere_2` | cam2->P2 | cam3->P2 | sum   |

and `J_S[p, j] = dS_p / dtheta_j`, one row per sphere and one column per joint.

- **Rows** are the red spheres: every red sphere in the URDF, and every TF frame called
  `red_sphere...`. Add or remove one while it runs and the matrix changes size.
- **Columns** are the cameras: every camera sensor in the URDF. The SO-101 URDF has three, so the
  default is 2 x 3. For the 2 x 2 of the picture:

```bash
ros2 param set /soa_jacobian cameras "['camera_2', 'camera_3']"
```

A sphere that exists only in Gazebo or only as an RViz marker is not found: it must be in the
URDF or in TF.

If the spheres are far apart, `sum` can point the cameras between them, so that none is seen. Then
use `max`: every sphere needs one good camera.

```bash
ros2 param set /soa_jacobian camera_reduce max
```

### Move the spheres while it runs

The spheres of the URDF are fixed to the robot. To move them, start the robot without them and
let `sphere_node` make them:

```bash
ros2 launch digital_twin gazebo.launch.py spheres:=false     # terminal 1
ros2 run soa_general sphere_node                             # terminal 2
ros2 launch soa_general soa.launch.py                        # terminal 3

ros2 param set /soa_spheres red_sphere "[0.15, -0.35, 0.12]"     # move: x, y, z in m
ros2 param set /soa_spheres red_sphere_3 "[0.0, -0.3, 0.2]"      # add a third one
ros2 param set /soa_spheres red_sphere_3 "[]"                    # take it away
```

It moves the sphere in Gazebo, in TF and on `/soa/spheres` (a MarkerArray for RViz). The arm then
looks for the best pose again. `black_sphere...` places an obstacle in the same way.

| Topic | Content |
|---|---|
| `/soa/S_matrix`, `/soa/theta_matrix` | spheres x cameras |
| `/soa/S_vec`, `/soa/J_S` | one row per sphere |
| `/soa/value`, `/soa/jacobian`, `/soa/value_2` | the single score, its gradient, the worst S_p |
| `/soa/state` | all of it in one JSON message, for the controller |
| `/soa/controller_status` | what the controller is doing |

The matrices carry their row and column names in `layout.dim[].label`. The older controllers
that read `/soa/J_S` or 6 values from `/soa/jacobian` work with this node too.

## The controller

It takes a small step, measures the score, keeps the pose if the score rose and goes back if it
did not. It stops when no step helps, and starts again if a sphere moves, appears or disappears.

`strategy` chooses how it picks a step:

| | |
|---|---|
| `aim` (default) | predicts the aim error of every camera/sphere pair, so a camera that is on target stays on target |
| `pinv` | damped pseudo-inverse of J_S: `J_S dtheta = weights` |
| `gradient` | steepest ascent |

If a sphere moves, the controller follows it, and climbs again when it stands still.
`tracking: true` makes it always follow and never finish.

## Safety

- The arm does not move until the robot model agrees with TF (2 mm, 0.5 deg) and the gradient
  agrees with a numerical one. This is the check that would have found the `jacob0()` fault.
- It stops with a message if small steps keep lowering the score where the Jacobian predicts a
  rise. It does not flip joint signs.
- It keeps the arm above the floor (`floor_height`, `floor_margin`) and off the spheres
  (`clearance`). The score only rewards aim: without this, a camera can drive into the sphere it
  looks at. The check uses link frames and rough link ends, **not the meshes**, and it does not
  know about the table, cables or the arm hitting itself.
- `max_speed` is 0.5 rad/s. `dry_run: true` prints the first move without sending it.

Not tried on the real arm. Start there with `dry_run`, then a low `max_speed`, a larger
`clearance`, and a hand on the power switch.

## Settings

All settings, with comments, are in `config/soa.yaml`. Give your own file with
`params:=/path/to/my.yaml`. The Jacobian node accepts changes while it runs; the controller reads
its settings at the start.

To get the old one-camera-per-sphere score of `soa_jacobian_cam_general.py`:
`pairs: ['red_sphere:camera_3', 'red_sphere_2:camera_2']`.

## Files

| | |
|---|---|
| `robot_model.py` | URDF -> link poses, Jacobians, cameras, spheres |
| `soa_core.py` | the maths: S, S_vec, J_S, scores, occlusion |
| `ascent.py` | how the controller chooses and judges steps |
| `guard.py` | floor and sphere clearance |
| `jacobian_node.py`, `controller_node.py`, `sphere_node.py` | the ROS side |

To add a score function, a way to combine cameras or a step strategy, write one function and add
it to `SCORES`, `reduce_scores` or `STRATEGIES`.

Tests (no ROS needed): `python3 -m pytest test`
