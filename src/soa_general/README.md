# soa_general

A Jacobian node and a controller node for any number of cameras and spheres. The robot, cameras
and spheres are read from `/robot_description` and TF.

```bash
ros2 launch soa_general soa.launch.py                      # both nodes, the arm moves
ros2 launch soa_general soa.launch.py controller:=false    # only the matrices
```

## Jacobian node

For 2 spheres and 2 cameras it builds:

|                | camera_2 | camera_3 | S_p |
|----------------|----------|----------|-----|
| `red_sphere`   | S_11     | S_12     | S_11 + S_12 |
| `red_sphere_2` | S_21     | S_22     | S_21 + S_22 |

`J_S` has one row per sphere and one column per joint: `J_S[p, j] = dS_p / dtheta_j`.

Rows are the red spheres in the URDF plus every TF frame called `red_sphere...`. Columns are the
camera sensors in the URDF. A sphere that is only in Gazebo or only an RViz marker is not found.

```bash
ros2 param set /soa_jacobian cameras "['camera_2', 'camera_3']"   # use only these cameras
ros2 param set /soa_jacobian camera_reduce max                    # one good camera per sphere
```

Use `max` when the spheres are far apart. With `sum` the cameras can end up pointing between them.

| Topic | Content |
|---|---|
| `/soa/S_matrix`, `/soa/theta_matrix` | spheres x cameras |
| `/soa/S_vec`, `/soa/J_S` | one row per sphere |
| `/soa/value`, `/soa/jacobian` | the final score and its gradient |
| `/soa/value_2` | the worst S_p |
| `/soa/state` | everything in one JSON message, for the controller |
| `/soa/controller_status` | what the controller is doing |

## Moving the spheres

The normal spheres are fixed to the robot URDF. Start without them and use `sphere_node`:

```bash
ros2 launch digital_twin gazebo.launch.py spheres:=false     # terminal 1
ros2 run soa_general sphere_node                             # terminal 2
ros2 launch soa_general soa.launch.py                        # terminal 3

ros2 param set /soa_spheres red_sphere "[0.15, -0.35, 0.12]"     # move (x, y, z in m)
ros2 param set /soa_spheres red_sphere_3 "[0.0, -0.3, 0.2]"      # add
ros2 param set /soa_spheres red_sphere_3 "[]"                    # remove
```

`black_sphere...` works the same way for obstacles. Markers for RViz are on `/soa/spheres`.

For the sphere that moves in a circle, change `random_sphere_1.urdf.xacro` to
`random_sphere.urdf.xacro` in `digital_twin/urdf/so_finale.urdf.xacro`, build again, and launch
`gazebo2.launch.py`.

## Controller node

Takes a small step and measures the score. If the score went up it keeps the pose, if not it goes
back and tries a smaller step. It stops when no step helps, and starts again when a sphere moves.

`strategy` in the config sets how the step is chosen:

- `aim` (default): predicts how the aim of each camera changes
- `pinv`: damped pseudo-inverse of `J_S`
- `gradient`: steepest ascent

All settings are in `config/soa.yaml`. Use your own file with `params:=/path/to/my.yaml`.

## Before using the real arm

This is only tested in simulation. For the first real run use `dry_run: true` (prints the first
move without sending it), then a low `max_speed`, a larger `clearance`, and stay next to the power
switch.

- The arm stays above the floor (`floor_height`, `floor_margin`) and away from the spheres
  (`clearance`). This uses the link frames, **not the meshes**.
- It does not know about the table, the cables, or the arm hitting itself.
- It does not move if the robot model does not match TF, or if the Jacobian does not match a
  numerical one. It stops if the score keeps going down where it should go up.

## Test cases

Sphere positions for the five cases in the main README. All start with the joints at zero.

| Case | Spheres (x, y, z in m) | `sum` (of 3) | `max` (of 1) |
|---|---|---|---|
| 1 | (0.2, -0.4, 0.1) (0.1, -0.3, 0.1) | 2.20 | 0.91 |
| 2 | (0.25, -0.3, 0.05) (-0.25, -0.3, 0.05) | 0.49, sees 0 of 2 | 0.93 |
| 3 | (0, -0.35, 0.3) (0.05, -0.3, 0.05) | 1.59 | 0.85 |
| 4 | (0.1, -0.35, 0.05) (0, -0.35, 0.05) (0.05, -0.3, 0.12) | 2.18 | 0.91 |
| 5 | (0.2, -0.3, 0.05) (-0.2, -0.3, 0.1) (0, -0.4, 0.25) | 0.72, sees 2 of 3 | 0.70 |

With only `camera_2` and `camera_3`, starting from the final pose of case 1, the score went from
1.27 to 1.78 (of 2) in 22 moves.

Unit tests, no ROS needed: `python3 -m pytest test`
