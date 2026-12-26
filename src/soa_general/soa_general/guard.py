"""Keeps the arm above the floor and away from the spheres. No ROS.

The SOA score only rewards aim, so nothing in it stops the arm from driving into
the sphere it is looking at. This guard does.

It checks the frame of every link the joints can move (cameras included) and a
rough far end of each link (twice its centre of mass), not the exact meshes:
leave some margin.
"""

import numpy as np


class ArmGuard:

    def __init__(self, model, joints, floor=None, clearance=None):
        """floor: lowest allowed height [m]; clearance: least distance to the surface
        of any sphere [m]. None switches that part off.
        """

        self.model, self.joints = model, list(joints)
        self.floor, self.clearance = floor, clearance
        self.rest = {}                  # positions of the joints that are not used
        self.spheres = []               # (centre, radius), kept up to date by the caller
        self.points = []                # (link, offset)

        for link in model.links:

            if not set(model.moving_joints(link)) & set(joints):
                continue

            # A frame at the same place as its parent adds nothing.
            j = model.parent_joint[link]
            if not (j.type == "fixed" and np.allclose(j.origin[:3, 3], 0)):
                self.points.append((link, None))

            far = model.far_points.get(link)
            if far is not None and np.linalg.norm(far) > 0.01:
                offset = np.eye(4)
                offset[:3, 3] = far
                self.points.append((link, offset))

    def __call__(self, q):
        """Return every margin [m] and its gradient. All must stay >= 0."""

        q = {**self.rest, **dict(zip(self.joints, q))}
        for j in self.model.movable:
            q.setdefault(j, 0.0)

        margins, slopes = [], []

        for link, offset in self.points:

            t, jac = self.model.pose_and_jacobian(link, q, self.joints, offset)
            at = t[:3, 3]

            if self.floor is not None:
                margins.append(at[2] - self.floor)
                slopes.append(jac[2])

            if self.clearance is not None:
                for centre, radius in self.spheres:
                    away = at - centre
                    distance = max(np.linalg.norm(away), 1e-9)
                    margins.append(distance - radius - self.clearance)
                    slopes.append(away / distance @ jac[:3])

        return (np.array(margins), np.array(slopes).reshape(len(margins), len(self.joints)))
