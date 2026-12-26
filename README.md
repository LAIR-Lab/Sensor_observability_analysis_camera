# Sensor Observability Analysis — Camera (SOA)

> **Status: Stable**

An open-source ROS 2 implementation of **Sensor Observability Analysis (SOA)** for
USB-camera viewpoints. Two nodes work together to move a robot arm with one or more
cameras toward a better view of one or more points of interest (POIs), by climbing a
visibility score — demonstrated on a SO-101 arm in Gazebo.

![The arm follows a moving sphere with three cameras](docs/images/orbit_follow.gif)

*The arm follows a moving sphere. Right: what its three cameras see. Twice real speed. In this
scene the sphere goes under the floor for a quarter of its circle, so it is hidden there.*

## Features

- SOA visibility score and Jacobian computation
- TF-based camera and POI tracking
- Gradient ascent viewpoint optimization
- Gazebo Harmonic simulation with RViz2 visualization
- General nodes for any number of cameras and POIs (`soa_general`)

## Requirements

- Ubuntu 24.04
- ROS 2 Jazzy
- Gazebo Harmonic
- Python 3.12 with `numpy`, `scipy` and `pyyaml`

## Build

```bash
cd ~/<ros2_ws>
git clone https://github.com/LAIR-Lab/Sensor_observability_analysis_camera.git
colcon build
source install/setup.bash
```

## Packages

| Package | What it is |
|---|---|
| `digital_twin` | SO-101 robot model, cameras, red spheres and the Gazebo/RViz2 launch files |
| `soa_general` | the Jacobian node and the controller node |

The older nodes (`sensor_observability_analysis_py`) are on the
[`old-version`](https://github.com/LAIR-Lab/Sensor_observability_analysis_camera/tree/old-version)
branch. Their camera Jacobian comes from `jacob0()` of Robotics Toolbox 1.6.0, which misreads
joint axes that are tilted in the URDF, so their gradient is wrong for this arm (the score is
right). `soa_general` does not use Robotics Toolbox.

## How it works

```
/joint_states, TF, URDF ──► Jacobian node ──► /soa/state ──► Controller node ──► arm trajectory
        ▲                                                                              │
        └──────────────────────────── the arm moves ◄──────────────────────────────────┘
```

1. **Jacobian node** finds the cameras and the red spheres by itself and builds the S matrix:
   one row per sphere, one column per camera. It publishes the matrix, one score, and the
   gradient of that score for each joint.
2. **Controller node** takes a small step, measures the score, keeps the pose if the score
   rose and goes back if it did not. It stops when no step helps.

## Usage

```bash
ros2 launch digital_twin gazebo.launch.py                 # terminal 1: simulation
ros2 launch soa_general soa.launch.py controller:=false   # terminal 2: only look at the matrices
ros2 launch soa_general soa.launch.py                     # or: both nodes, the arm moves
```

Use only some of the cameras (default: all of them):

```bash
ros2 param set /soa_jacobian cameras "['camera_2', 'camera_3']"
```

### Move the spheres with parameters

```bash
ros2 launch digital_twin gazebo.launch.py spheres:=false     # terminal 1
ros2 run soa_general sphere_node                             # terminal 2
ros2 launch soa_general soa.launch.py                        # terminal 3

ros2 param set /soa_spheres red_sphere "[0.15, -0.35, 0.12]"     # move: x, y, z in m
ros2 param set /soa_spheres red_sphere_3 "[0.0, -0.3, 0.2]"      # add a third one
ros2 param set /soa_spheres red_sphere_3 "[]"                    # take it away
```

If the spheres are far apart, use the setting where every sphere needs one good camera:

```bash
ros2 param set /soa_jacobian camera_reduce max
```

### Moving sphere

In `src/digital_twin/urdf/so_finale.urdf.xacro`, change `random_sphere_1.urdf.xacro` to
`random_sphere.urdf.xacro` and build again. Then:

```bash
ros2 launch digital_twin gazebo2.launch.py    # terminal 1: the sphere moves in a circle
ros2 launch soa_general soa.launch.py         # terminal 2
```

The controller notices by itself that the sphere moves and follows it.

Topics, settings and safety notes: [`src/soa_general/README.md`](src/soa_general/README.md).

## Results

All in Gazebo, not yet on the real arm. The best possible score is the number of cameras.

### Two still spheres

![Before and after](docs/images/before_after.png)

| Cameras | Start | End | Moves |
|---|---|---|---|
| `camera_1`, `camera_2`, `camera_3` | 0.299 | 2.195 of 3 | 11 |
| `camera_2`, `camera_3` | 1.273 | 1.781 of 2 | 22 |

### Five set-ups with 2 or 3 spheres, three cameras

![Final poses of the five cases](docs/images/five_cases.png)

| Case | Spheres (x, y, z in m) | `sum` (default): score of 3, spheres seen | `max`: score of 1, spheres seen |
|---|---|---|---|
| 1 | (0.2, -0.4, 0.1) (0.1, -0.3, 0.1) | 2.20, 2 of 2 | 0.91, 2 of 2 |
| 2 | (0.25, -0.3, 0.05) (-0.25, -0.3, 0.05) | 0.49, **0 of 2** | 0.93, 2 of 2 |
| 3 | (0, -0.35, 0.3) (0.05, -0.3, 0.05) | 1.59, 2 of 2 | 0.85, 2 of 2 |
| 4 | (0.1, -0.35, 0.05) (0, -0.35, 0.05) (0.05, -0.3, 0.12) | 2.18, 3 of 3 | 0.91, 3 of 3 |
| 5 | (0.2, -0.3, 0.05) (-0.2, -0.3, 0.1) (0, -0.4, 0.25) | 0.72, **2 of 3** | 0.70, 3 of 3 |

Every run starts with all joints at zero. "Seen" means that the centre of the sphere is inside at
least one camera picture. With `sum`, spheres that are far apart make the arm point its cameras
between them. The two scores have different scales, so compare the spheres seen, not the numbers.

### One moving sphere

![Score over one orbit](docs/images/orbit_score.png)

The sphere moves in a circle at 0.5 rad/s. Over one orbit the score is -0.63 on average with the
arm still, and 2.37 of 3 when it follows (lowest 2.00). This is one run, after the arm had caught
up with the sphere, and with collisions switched off in the simulation. The score measures aim
only: it does not know that the floor hides the sphere.

## The maths

**Score formula:**

```
θ = angle between camera axis and direction to POI
S = 1 - θ / fov          (fov = 60°, not clamped — can go negative)
```

Though the theoretical formula for it is :


$$
T_{\text{uni}}(\hat{\mathbf{s}},\mathbf{p}_{\mathrm{poi}})=
\left(
\frac{\theta^{i}_{\mathrm{FOV}}-\theta^{i}}
{\theta^{i}_{\mathrm{FOV}}}
\right)
$$

$$
s^{i}=
\left(
\frac{\overline{\mathrm{FOV}}^{i}-\theta^{i}}
{\overline{\mathrm{FOV}}^{i}}
\right)
$$

For Obstacles Occlusions:

$$
\tilde{\mathbf{s}}^{i}=
\left(
T_{\text{uni}}(\hat{\mathbf{s}},\mathbf{p}_{\mathrm{poi}})
\-
\textstyle\sum_i \lambda_i
T_{\text{uni}}(\mathbf{p}_{\mathrm{poi}},\mathbf{p}_{\mathrm{obs}})
\right)
$$

The practical formual removes the max function to deal with extreme cases when the angle is more than 60 /degrees

# Handling multiple Point of Interests(POI)
Till now only single POI was being handles by a single uni-directional sensor. We extended the SOA's capability to include multiple cameras by modifying the equation as follows:

$$
S^{i} = T_{\text{uni}}(\hat{\mathbf{s_{i}}},\mathbf{p^{i}}_{\mathrm{poi}})=
\left(
\frac{\theta^{i}_{\mathrm{FOV}}-\theta^{i}}
{\theta^{i}_{\mathrm{FOV}}}
\right)
$$

$$
\mathbf{S} = [S_1,\ S_2,\ S_3,\ \dots,\ S_N]^{T}
$$

$$
S_{agg} = \Gamma_{\min}^{k}(\mathbf{S}) = -\frac{1}{k} \ln \left( \sum_{c=1}^{N} e^{-k S_c} \right), \qquad
k = 20
$$

$$
w_c = \frac{e^{-k S_c}}{\displaystyle\sum_{c'=1}^{N} e^{-k S_{c'}}}, \qquad
J_{agg} = \sum_{c=1}^{N} w_c J_c
$$

$$\text{LSE}_{-k}(\mathbf{S})$$ \ $$\text{softmin}_k(\mathbf{S})$$ is used in SOA to include the weightage for all available sensors's SOA values, something which hardmax failed to achieve.
The aggregate Jacobian calculates the best trajectory goals including multiple Jacobians from **N** different cameras mounted on the robot.

Basically the weakest $$\text{SOA}_i$$ for a $$\text{camera}_i$$ would have the highest influence on the trajectory of the robot.

# Bonus Primitive SOA (for Bi-directional sensors)

The Force-Torque sensor version is on the `old-version` branch.
See the [SOA_FT README](docs/SOA_ft_sensor.md).
