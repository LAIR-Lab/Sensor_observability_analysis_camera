"""The controller's decision logic: where should the joints go next? No ROS.

A trust-region climb. From the best pose so far it takes the step that should
raise the score most, looks at the score that was really measured, and then
  - keeps the pose if the score rose, and allows a bigger step next time if the
    rise was close to the prediction;
  - otherwise returns to the best pose and takes a smaller step from there.
It is finished when no step brings a worthwhile rise.

Comparing the predicted with the measured change also exposes a wrong Jacobian:
small steps then lower the score where they should raise it, and the climb stops
with a clear message. (Flipping the joint's sign instead would hide the fault.)
"""

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.optimize import minimize


@dataclass
class Observation:
    """What the Jacobian node measured, for the commanded joints only."""
    q: np.ndarray
    value: float
    grad: np.ndarray
    J_S: np.ndarray
    row_weights: np.ndarray
    model: Any                      # soa_core.LocalModel around q


@dataclass
class AscentConfig:
    strategy: str = "aim"
    step_start: float = np.deg2rad(3.0)     # largest joint move of the first step
    step_max: float = np.deg2rad(6.0)
    step_min: float = np.deg2rad(0.1)
    damping: float = 0.2                    # of "pinv", relative to the size of J_S
    min_gain: float = 1e-4                  # a smaller predicted rise is not worth a move
    patience: int = 8                       # give up when this many moves in a row ...
    patience_gain: float = 2e-3             # ... gained less than this together
    max_moves: int = 300
    tracking: bool = False                  # moving POIs: always continue from the
                                            # latest pose, never go back or finish
    target: float = 0.0                     # stop once this score is reached; 0 = off
    limit_margin: float = np.deg2rad(1.0)
    kicks: int = 0                          # random restarts after converging
    kick_size: float = np.deg2rad(30.0)

    def __post_init__(self):
        if self.strategy not in STRATEGIES:
            raise ValueError(f"unknown strategy '{self.strategy}' "
                             f"(use {', '.join(STRATEGIES)})")
        if not 0 < self.step_min <= self.step_start <= self.step_max:
            raise ValueError("need 0 < step_min <= step_start <= step_max")


@dataclass
class Action:
    kind: str                       # "move", "hold", "done" or "fault"
    q: np.ndarray = None
    message: str = ""


@dataclass
class Region:
    """Steps that are allowed: low <= step <= high and slopes @ step >= least."""
    size: float
    low: np.ndarray
    high: np.ndarray
    slopes: np.ndarray
    least: np.ndarray

    def solve(self, function, start):
        """Minimise function(step) -> (value, gradient) inside the region."""
        extra = []
        if len(self.least):
            extra = [dict(type="ineq", fun=lambda x: self.slopes @ x - self.least,
                          jac=lambda x: self.slopes)]
        out = minimize(function, start, jac=True, method="SLSQP", constraints=extra,
                       bounds=list(zip(self.low, self.high)),
                       options=dict(maxiter=60, ftol=1e-8))
        step = np.clip(out.x, self.low, self.high)
        return step if np.isfinite(step).all() else np.zeros(len(start))

    def fit(self, direction):
        """Stretch a direction to the full step size and fit it into the region."""
        size = np.abs(direction).max()
        if size < 1e-12:
            return np.zeros(len(direction))
        want = direction / size * self.size
        return self.solve(lambda x: (0.5 * (x - want) @ (x - want), x - want),
                          np.zeros(len(want)))


# ----------------------------------------------------------------- strategies
#
# Each returns a joint step inside the region.
# To add one, write the function and put it in STRATEGIES.

def _aim(obs, region, cfg):
    """Best step according to the predicted aim error of every camera/POI pair."""
    def cost(x):
        value, grad = obs.model(x)
        return -value, -grad
    return region.solve(cost, np.zeros(len(obs.q)))


def _pinv(obs, region, cfg):
    """Raise every row of S_vec at the rate its weight asks for:  J_S dq = weights.

    Damped pseudo-inverse of the picture's J_S:  dq = J^T (J J^T + c I)^-1 w
    """
    jjt = obs.J_S @ obs.J_S.T
    size = np.trace(jjt) / len(jjt)
    if size < 1e-14:
        return np.zeros(len(obs.q))
    lam = cfg.damping ** 2 * size
    return region.fit(obs.J_S.T @ np.linalg.solve(jjt + lam * np.eye(len(jjt)),
                                                  obs.row_weights))


def _gradient(obs, region, cfg):
    """Steepest ascent on the combined score."""
    return region.fit(obs.grad)


STRATEGIES = {"aim": _aim, "pinv": _pinv, "gradient": _gradient}


class Ascent:

    # A wrong Jacobian shows in small steps, where the prediction must hold.
    FAULT_STEP = np.deg2rad(1.5)
    FAULT_COUNT = 3

    def __init__(self, lower, upper, config=None, guard=None, seed=0):
        """guard(q) -> (margins (g,), gradients (g, n)): every margin is kept >= 0,
        for example the height of each link above the floor.
        """
        self.cfg = config or AscentConfig()
        self.lower = np.asarray(lower, float) + self.cfg.limit_margin
        self.upper = np.asarray(upper, float) - self.cfg.limit_margin
        self.guard = guard
        self.rng = np.random.default_rng(seed)
        self.reset()

    def reset(self):
        self.step = self.cfg.step_start
        self.base = None                # best observation of this climb
        self.best = None                # best observation of all climbs (kicks)
        self.predicted = None
        self.history = []               # score of the base after each move
        self.ratios = []                # measured / predicted rise of each move
        self.moves = 0
        self.kicks_left = self.cfg.kicks
        self.kicking = False
        self.wrong = 0
        self.blocked = {}               # joint -> direction it could not move in
        self.finished = False

    def report_blocked(self, joint, direction):
        """Tell the climb that `joint` physically cannot move in `direction`."""
        self.blocked[joint] = np.sign(direction)

    # ------------------------------------------------------------ step choice

    def _region(self, q):

        # A joint that starts outside its limits is not pushed further out, but
        # is not jumped back inside either.
        low = np.minimum(0.0, np.maximum(-self.step, self.lower - q))
        high = np.maximum(0.0, np.minimum(self.step, self.upper - q))

        for joint, sign in self.blocked.items():
            if sign > 0:
                high[joint] = 0.0
            else:
                low[joint] = 0.0

        slopes, least = np.zeros((0, len(q))), np.zeros(0)
        if self.guard is not None:
            margins, g = self.guard(q)
            reach = np.abs(g).sum(axis=1)           # 0: no joint can change this one
            near = (margins < 1.5 * reach * self.step) & (reach > 1e-9)
            slopes = g[near]
            least = np.minimum(0.0, margins[near]) - margins[near]

        return Region(self.step, low, high, slopes, least)

    def _propose(self, obs):
        """Best step from this pose, with its predicted rise."""

        region = self._region(obs.q)
        now = obs.model(np.zeros(len(obs.q)))[0]
        best, rise = None, 0.0

        # Plain gradient as a second opinion if the strategy finds nothing.
        for name in dict.fromkeys((self.cfg.strategy, "gradient")):

            step = STRATEGIES[name](obs, region, self.cfg)

            if self.guard is not None:
                floor = np.minimum(0.0, self.guard(obs.q)[0]) - 1e-6
                for _ in range(12):
                    if (self.guard(obs.q + step)[0] >= floor).all():
                        break
                    step = 0.5 * step
                else:
                    continue

            gain = obs.model(step)[0] - now
            if gain > rise:
                best, rise = step, gain
            if rise > self.cfg.min_gain:
                break

        return best, rise

    # ------------------------------------------------------------- main entry

    def update(self, obs):
        """Give the latest measurement (arm at rest); get the next action."""

        cfg = self.cfg

        if self.finished:
            return Action("done", self.best.q, "already finished")

        if cfg.tracking:
            return self._track(obs)

        note = ""

        if self.base is None or self.kicking:
            self.base, self.kicking = obs, False
            self.history = [obs.value]

        elif self.predicted is not None:

            gain = obs.value - self.base.value
            ratio = gain / self.predicted
            size = np.abs(obs.q - self.base.q).max()
            self.ratios.append(ratio)

            if size <= self.FAULT_STEP and self.predicted > 5 * cfg.min_gain:
                self.wrong = self.wrong + 1 if ratio < 0 else 0

            if gain > 0 and ratio > 0.05:
                self.base = obs
                if ratio > 0.6:
                    self.step = min(cfg.step_max, self.step * 1.6)
                elif ratio < 0.25:
                    self.step *= 0.5
                note = f"kept: {gain:+.4f} (predicted {self.predicted:+.4f})"
            else:
                self.step = 0.4 * min(self.step, max(size, cfg.step_min))
                note = f"undone: {gain:+.4f} (predicted {self.predicted:+.4f})"

            self.history.append(self.base.value)

        if self.best is None or self.base.value > self.best.value:
            self.best = self.base

        if self.wrong >= self.FAULT_COUNT:
            self.finished = True
            return Action("fault", self.best.q,
                          f"{self.wrong} small steps in a row lowered the score where the "
                          "Jacobian predicts a rise: the Jacobian does not fit this robot")

        if cfg.target > 0 and self.best.value >= cfg.target:
            return self._finish(f"target {cfg.target:g} reached")

        if self.moves >= cfg.max_moves:
            return self._finish(f"stopped after {self.moves} moves")

        slow = (len(self.history) > cfg.patience and
                self.history[-1] - self.history[-1 - cfg.patience] < cfg.patience_gain)

        # If the full step promises nothing, look closer before giving up.
        while self.step >= cfg.step_min and not slow:
            step, rise = self._propose(self.base)
            if step is not None and rise > cfg.min_gain:
                self.predicted = rise
                self.moves += 1
                return Action("move", self.base.q + step, note)
            self.step *= 0.5

        if self.kicks_left > 0:
            target = self._kick()
            if target is not None:
                return Action("move", target, "converged; random kick to look further")

        return self._finish("converged: no step raises the score any more")

    def _kick(self):

        self.kicks_left -= 1
        size = self.cfg.kick_size
        if self.guard is not None:
            least = np.minimum(0.0, self.guard(self.best.q)[0]) - 1e-9

        for _ in range(100):
            target = np.clip(self.best.q + self.rng.uniform(-size, size, len(self.best.q)),
                             self.lower, self.upper)
            if self.guard is None or (self.guard(target)[0] >= least).all():
                self.step = self.cfg.step_start
                self.predicted, self.kicking, self.wrong = None, True, 0
                self.moves += 1
                return target
        return None

    def _track(self, obs):

        self.base = self.best = obs
        self.step = self.cfg.step_max
        while self.step >= self.cfg.step_min:
            step, rise = self._propose(obs)
            if step is not None and rise > self.cfg.min_gain:
                self.moves += 1
                return Action("move", obs.q + step, f"tracking: {obs.value:.4f}")
            self.step *= 0.5
        return Action("hold", obs.q, "on target")

    def _finish(self, why):
        self.finished = True
        if self.suspicious():
            why += (". WARNING: most moves did not change the score as predicted, "
                    "so check the Jacobian")
        return Action("done", self.best.q, why)

    def suspicious(self):
        """True if the predictions were wrong for most of the moves."""
        good = sum(0.3 < r < 3.0 for r in self.ratios)
        return len(self.ratios) >= 4 and good < 0.5 * len(self.ratios)
