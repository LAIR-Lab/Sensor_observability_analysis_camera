# Sensor Observability Analysis for cameras (SOA)

> **Status:** tested in simulation (Gazebo). Not on the real arm yet.

ROS 2 implementation of **Sensor Observability Analysis (SOA)** for USB cameras. It moves a robot
arm with one or more cameras to a pose where the cameras see the points of interest (POIs) better.
The demo uses a SO-101 arm with three cameras, and red spheres as the POIs.

![The arm follows a moving sphere with three cameras](docs/images/orbit_follow.gif)

*Left: the arm following a sphere (2x speed). Right: its three cameras. The sphere goes under the
floor for a quarter of the circle, so the cameras lose it there.*

## Build

Needs Ubuntu 24.04, ROS 2 Jazzy, Gazebo Harmonic, and Python with `numpy`, `scipy` and `pyyaml`.

```bash
cd ~/<ros2_ws>
git clone https://github.com/LAIR-Lab/Sensor_observability_analysis_camera.git
colcon build
source install/setup.bash
```

## Run

```bash
ros2 launch digital_twin gazebo.launch.py    # terminal 1
ros2 launch soa_general soa.launch.py        # terminal 2, the arm starts moving
```

Add `controller:=false` to the second one to only see the matrices.

- `digital_twin`: the robot, cameras, spheres and Gazebo launch files
- `soa_general`: the Jacobian node and the controller node. Its [README](src/soa_general/README.md)
  has the settings, the topics, and how to move the spheres.

## Results

![Before and after](docs/images/before_after.png)

With two spheres and three cameras the score goes from 0.30 to 2.20 (3 is the maximum) in 11 moves.

![Final poses of the five cases](docs/images/five_cases.png)

Five sets of sphere positions. `sum` adds up all the cameras. It works when the spheres are close
together, but when they are far apart the cameras end up pointing between them (cases 2 and 5).
`max` only asks for one good camera per sphere, and it saw every sphere in all five cases.

![Score over one orbit](docs/images/orbit_score.png)

One sphere moving in a circle at 0.5 rad/s, one run, collisions switched off. The average score is
2.37 when the arm follows and -0.63 when it stands still. The score only measures aim, so it does
not know that the floor hides the sphere.

## Maths

The score of one camera and one POI:

```math
S = T_{\text{uni}}(\hat{\mathbf{s}},\mathbf{p}_{\mathrm{poi}}) = \frac{\theta_{\mathrm{FOV}}-\theta}{\theta_{\mathrm{FOV}}}
```

$\theta$ is the angle between the camera axis and the direction to the POI, and
$\theta_{\mathrm{FOV}}$ = 60°. The theoretical formula also has a max with 0. We removed it in
practice, so the score goes negative when the angle is more than 60° and there is still a gradient
to follow.

With obstacles in the way:

```math
\tilde{S} = T_{\text{uni}}(\hat{\mathbf{s}},\mathbf{p}_{\mathrm{poi}}) - \textstyle\sum_i \lambda_i T_{\text{uni}}(\mathbf{p}_{\mathrm{poi}},\mathbf{p}_{\mathrm{obs},i})
```

In `soa_general` $\lambda_i$ goes from 0 to 1, for how much obstacle $i$ covers the line of sight,
and the second $T_{\text{uni}}$ is left out.

### Multiple cameras and POIs

The scores form a matrix, with one row per POI $p$ and one column per camera $c$. For two of
each, with joint angles $\mathbf{q}$:

```math
\mathbf{S} = \begin{bmatrix} S_{11} & S_{12} \\ S_{21} & S_{22} \end{bmatrix}, \qquad
S_p = \sum_{c} S_{pc}, \qquad
J_p = \frac{\partial S_p}{\partial \mathbf{q}}
```

The POIs are then combined with a soft-min:

```math
S_{agg} = -\frac{1}{k} \ln \left( \sum_{p} e^{-k S_p} \right), \qquad
w_p = \frac{e^{-k S_p}}{\sum_{p'} e^{-k S_{p'}}}, \qquad
J_{agg} = \sum_{p} w_p J_p, \qquad k = 20
```

We use the soft-min so that every POI keeps some weight, which a hard min does not do. Basically,
the POI with the weakest $S_p$ has the highest influence on how the robot moves.

## Things to try

Start the simulation without the fixed spheres, so you can place your own:

```bash
ros2 launch digital_twin gazebo.launch.py spheres:=false    # terminal 1
ros2 run soa_general sphere_node                            # terminal 2
ros2 launch soa_general soa.launch.py                       # terminal 3
```

Then change things from a 4th terminal while it runs. The arm looks for the best pose again after
every change.

**Spheres** (x, y, z in metres)

```bash
ros2 param set /soa_spheres red_sphere "[0.15, -0.35, 0.12]"     # move a sphere
ros2 param set /soa_spheres red_sphere_3 "[0.0, -0.3, 0.2]"      # add one
ros2 param set /soa_spheres red_sphere_3 "[]"                    # remove it
ros2 param set /soa_spheres black_sphere "[0.1, -0.3, 0.2]"      # add an obstacle
```

**Cameras**

```bash
ros2 param set /soa_jacobian cameras "['camera_2', 'camera_3']"  # use only two cameras
ros2 param set /soa_jacobian cameras "['']"                      # back to all of them
```

**Score**

```bash
ros2 param set /soa_jacobian camera_reduce max     # one good camera per sphere (default: sum)
ros2 param set /soa_jacobian score cosine          # or gaussian (default: linear)

# give every sphere its own camera, and "['']" to undo it
ros2 param set /soa_jacobian pairs "['red_sphere:camera_3', 'red_sphere_2:camera_2']"
```

**Controller**

These are read at the start, so launch with `controller:=false` in terminal 3 and start the
controller yourself. Restart Gazebo in between if you want to compare from the same start pose.

```bash
ros2 run soa_general controller_node --ros-args -p strategy:=gradient   # or pinv (default: aim)
ros2 run soa_general controller_node --ros-args -p kicks:=2             # 2 random restarts
ros2 run soa_general controller_node --ros-args -p dry_run:=true        # only print the first move
```

If you find sphere positions where it gets stuck, please open an issue.

## Older version

The first nodes and the force-torque version ([SOA_FT](docs/SOA_ft_sensor.md)) are on the
[`old-version`](https://github.com/LAIR-Lab/Sensor_observability_analysis_camera/tree/old-version)
branch. The camera nodes there use `jacob0()` from Robotics Toolbox 1.6.0, which gives a wrong
Jacobian for this arm because some joint axes are tilted in the URDF.
