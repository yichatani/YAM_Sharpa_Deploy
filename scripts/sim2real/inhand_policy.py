"""The InHandSim2Real actor and its observation, in plain numpy.

Everything comes from a bundle written by DexOrchestra's
``scripts/inhand_sim2real/export_deploy_bundle.py`` (read from a live env), so
this file re-implements only the arithmetic, and ``check_parity.py`` checks it
against a simulator recording of the same checkpoint.

Frames and conventions (as in the simulator):
  palm frame  = hand root ``right_hand_C_MC``: +x palm normal (up when palm-up),
                +y thumb side, +z toward the fingers
  quaternions = (w, x, y, z); observations use w >= 0
  joints      = the env's hand order, which is also the Sharpa SDK order (0..21)

Actor observation (253): 4 frames of [joint pos, commanded target] normalised to
the target range (newest first) | 64-D BPS of the nominal block | object position
| object quaternion | current-to-goal axis-angle | gravity in the palm. Clamped
to +-clamp_abs_observations.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# ----------------------------------------------------------------------------- quaternions (wxyz)


def quat_mul(a, b):
    aw, ax, ay, az = np.moveaxis(np.asarray(a, np.float64), -1, 0)
    bw, bx, by, bz = np.moveaxis(np.asarray(b, np.float64), -1, 0)
    return np.stack([aw * bw - ax * bx - ay * by - az * bz,
                     aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw], -1)


def quat_conj(q):
    q = np.asarray(q, np.float64)
    return q * np.array([1.0, -1.0, -1.0, -1.0])


def canonical(q):
    q = np.asarray(q, np.float64)
    return np.where(q[..., :1] < 0.0, -q, q)


def quat_from_matrix(R):
    """Rotation matrix -> wxyz (w >= 0)."""
    R = np.asarray(R, np.float64)
    t = np.trace(R)
    if t > 0:
        s = np.sqrt(t + 1.0) * 2
        q = [0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s]
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        q = [(R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s]
    elif R[1, 1] > R[2, 2]:
        s = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        q = [(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s]
    else:
        s = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        q = [(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s]
    q = np.asarray(q)
    return canonical(q / np.linalg.norm(q))


def matrix_from_quat(q):
    w, x, y, z = np.asarray(q, np.float64) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def shortest_rotation_vector(q):
    """wxyz -> (axis * angle, angle), the simulator's _shortest_rotation_vector."""
    q = canonical(q)
    sin_half = np.linalg.norm(q[..., 1:], axis=-1)
    angle = 2.0 * np.arctan2(sin_half, np.maximum(q[..., 0], 0.0))
    scale = np.where(sin_half > 1e-7, angle / np.maximum(sin_half, 1e-9), 2.0)
    return q[..., 1:] * scale[..., None], angle


def rotation_angle(q_a, q_b):
    """Angle of the rotation taking q_b to q_a (rad)."""
    return shortest_rotation_vector(quat_mul(q_a, quat_conj(q_b)))[1]


# ----------------------------------------------------------------------------- bundle


@dataclass
class Bundle:
    meta: dict
    arrays: dict

    @classmethod
    def load(cls, folder: str | Path) -> "Bundle":
        z = np.load(Path(folder) / "bundle.npz", allow_pickle=False)
        arrays = {k: z[k] for k in z.files if k != "meta"}
        return cls(json.loads(str(z["meta"])), arrays)

    @property
    def lower(self):
        return self.arrays["hand_lower"].astype(np.float64)

    @property
    def upper(self):
        return self.arrays["hand_upper"].astype(np.float64)

    def T_palm_tag(self, top_downslope: bool = True) -> np.ndarray:
        """Tag frame (OpenCV/ArUco: x right, y printed top, z out of the face) in the palm frame.

        The tag sits centred on the stand's plate. ``top_downslope``: the code's top edge points down
        the plate's slope (toward the palm), the way it is stuck on now (checked 2026-12-14).
        """
        n = self.arrays["tag_plate_normal"].astype(np.float64)
        up = self.arrays["tag_plate_upslope"].astype(np.float64)
        y = -up if top_downslope else up
        T = np.eye(4)
        T[:3, :3] = np.stack([np.cross(y, n), y, n], 1)
        T[:3, 3] = self.arrays["tag_plate_centre"]
        return T

    def grasp(self, row: int) -> dict:
        a = self.arrays
        oid = str(a["bank_object_ids"][row])
        return dict(row=row, object_id=oid, scale=self.meta["asset_scales"].get(oid),
                    joint_pos=a["bank_joint_pos"][row].astype(np.float64),
                    joint_target=a["bank_joint_target"][row].astype(np.float64),
                    obj_pos=a["bank_object_pos_in_palm"][row].astype(np.float64),
                    obj_quat=canonical(a["bank_object_quat_in_palm"][row]),
                    palm_gap_mm=float(a["bank_static_palm_gap_mm"][row]))

    def grasp_rows(self, scale: float | None = None) -> np.ndarray:
        ids = self.arrays["bank_object_ids"]
        if scale is None:
            return np.arange(len(ids))
        s = np.array([self.meta["asset_scales"][str(i)] for i in ids])
        return np.nonzero(np.isclose(s, scale))[0]

    def default_grasp_row(self) -> int:
        """A typical grasp of the nominal block (scale 1, the real block the library is built around):
        among its rows whose palm gap and block position along the fingers are both within their
        interquartile ranges, the joint-space medoid. Other sizes: --grasp-row (--list-grasps)."""
        scales = sorted(set(self.meta["asset_scales"].values()))
        rows = self.grasp_rows(min(scales, key=lambda s: abs(s - 1.0)))
        gap = self.arrays["bank_static_palm_gap_mm"][rows]
        z = self.arrays["bank_object_pos_in_palm"][rows, 2]
        mid = lambda v: (v >= np.percentile(v, 25)) & (v <= np.percentile(v, 75))  # noqa: E731
        if (mid(gap) & mid(z)).sum() >= 5:
            rows = rows[mid(gap) & mid(z)]
        q = self.arrays["bank_joint_target"][rows].astype(np.float64)
        d = np.linalg.norm(q[:, None] - q[None], axis=-1).sum(1)
        return int(rows[np.argmin(d)])


# ----------------------------------------------------------------------------- actor


class NumpyActor:
    """Normalizer -> ELU MLP (SAPG leader embedding appended) -> mu, clamped to [-1, 1]."""

    def __init__(self, bundle: Bundle):
        a = bundle.arrays
        self.mean = a["actor_obs_mean"].astype(np.float32)
        self.std = np.sqrt(a["actor_obs_var"].astype(np.float32) + np.float32(1e-5))
        self.embedding = a["actor_embedding"].astype(np.float32)
        self.layers = []
        i = 0
        while f"actor_l{i}_w" in a:
            self.layers.append((a[f"actor_l{i}_w"].astype(np.float32), a[f"actor_l{i}_b"].astype(np.float32)))
            i += 1
        self.mu_w, self.mu_b = a["actor_mu_w"].astype(np.float32), a["actor_mu_b"].astype(np.float32)

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        x = np.clip((np.asarray(obs, np.float32) - self.mean) / self.std, -5.0, 5.0)
        if self.embedding.size:
            x = np.concatenate([x, np.broadcast_to(self.embedding, x.shape[:-1] + self.embedding.shape)], -1)
        for w, b in self.layers:
            x = x @ w.T + b
            x = np.where(x > 0, x, np.expm1(np.minimum(x, 0)))
        return np.clip(x @ self.mu_w.T + self.mu_b, -1.0, 1.0)


# ----------------------------------------------------------------------------- observation / action


class InHandController:
    """Observation history, goal bookkeeping and the action pipeline of the simulator."""

    def __init__(self, bundle: Bundle, seed: int | None = None):
        m = bundle.meta
        if list(m["obs_list"]) != ["proprio_history", "object_bps_64", "object_pos_rel_palm_noisy",
                                   "object_quat_rel_palm_noisy", "goal_rotation_error_palm_noisy",
                                   "gravity_in_palm"]:
            raise ValueError(f"unsupported obs_list {m['obs_list']}")
        self.bundle = bundle
        self.lower, self.upper = bundle.lower, bundle.upper
        self.span = self.upper - self.lower
        self.frames = int(m["history_frames"])
        self.alpha = float(m["hand_moving_average"])
        self.clamp = float(m["clamp_abs_observations"])
        self.bps = bundle.arrays["bps"].astype(np.float64)
        self.gravity = bundle.arrays["gravity_in_palm"].astype(np.float64)
        self.success_rad = float(m["success_threshold_rad"])
        edges = np.radians(m["goal_angle_bin_edges_deg"])
        self.bins = np.stack([edges[:-1], edges[1:]], 1)
        self.bin_p = np.asarray(m["goal_angle_bin_probabilities"], np.float64)
        self.rng = np.random.default_rng(seed)
        self.goal_axis = None        # palm-frame unit axis: goals step around it instead of random goals
        self.goal_step = 0.0
        self.final = None            # set_final: a chosen orientation, reached through goals of <= max_goal_rad
        self.final_reached = False
        self.plan_n = 0              # goals left to the chosen orientation, counting the current one
        self.max_goal_rad = float(self.bins[-1, 1])   # largest goal of training (60 deg)
        self.history = np.zeros((self.frames, 44))
        self.target = None
        self.goal = None
        self.successes = 0

    def normalise(self, q):
        return 2.0 * (np.asarray(q, np.float64) - self.lower) / self.span - 1.0

    def reset(self, joint_pos, target):
        """Start an episode: every history frame is the current state (fill_proprio_history)."""
        self.target = np.clip(np.asarray(target, np.float64), self.lower, self.upper)
        frame = np.concatenate([self.normalise(joint_pos), self.normalise(self.target)])
        self.history[:] = frame
        self.successes = 0
        self.goal = None

    def push(self, joint_pos):
        """New policy step: measured joints + the target commanded last step (update_proprio_history)."""
        self.history = np.roll(self.history, 1, axis=0)
        self.history[0] = np.concatenate([self.normalise(joint_pos), self.normalise(self.target)])

    def set_axis_goals(self, axis, step_rad):
        """Continuous rotation: every goal is the previous one turned by step_rad about a fixed palm-frame axis
        (right hand rule). None: random goals as in training."""
        if axis is None:
            self.goal_axis = None
            return
        a = np.asarray(axis, np.float64)
        self.goal_axis, self.goal_step = a / np.linalg.norm(a), float(step_rad)

    def set_final(self, quat):
        """Go to one chosen orientation (palm frame, wxyz) instead of random goals. The goals are equal steps
        of at most max_goal_rad along the shortest rotation from the block to it, planned again from the block
        after each step; final_reached turns True when the block is within the success threshold of it.
        None: back to random (or axis) goals."""
        self.final = None if quat is None else canonical(np.asarray(quat, np.float64))
        self.final_reached = False
        self.goal = None
        self.plan_n = 0

    def plan_step(self, obj_quat):
        """(next goal toward final, number of steps left including it) from the block's orientation."""
        obj_quat = canonical(obj_quat)
        rv, ang = shortest_rotation_vector(quat_mul(self.final, quat_conj(obj_quat)))
        n = max(1, int(np.ceil(float(ang) / self.max_goal_rad - 1e-9)))
        if n == 1:
            return self.final.copy(), 1
        h = float(ang) / n / 2
        delta = np.concatenate([[np.cos(h)], rv / float(ang) * np.sin(h)])
        return canonical(quat_mul(delta, obj_quat)), n

    def sample_goal(self, obj_quat):
        if self.final is not None:
            self.goal, self.plan_n = self.plan_step(obj_quat)
            return rotation_angle(self.goal, obj_quat)
        if self.goal_axis is not None:
            h = self.goal_step / 2
            delta = np.concatenate([[np.cos(h)], self.goal_axis * np.sin(h)])
            # chain from the goal just reached, so the block follows one great circle; from the block itself
            # at the start, after 'g', or when the chained goal would be beyond the trained goal range
            chain = self.goal is not None and rotation_angle(self.goal, obj_quat) < self.success_rad
            goal = quat_mul(delta, self.goal if chain else obj_quat)
            if rotation_angle(goal, obj_quat) > self.bins[-1, 1]:
                goal = quat_mul(delta, obj_quat)
            self.goal = canonical(goal)
            return rotation_angle(self.goal, obj_quat)
        b = self.rng.choice(len(self.bins), p=self.bin_p)
        angle = self.rng.uniform(*self.bins[b])
        axis = self.rng.normal(size=3)
        axis /= max(np.linalg.norm(axis), 1e-9)
        delta = np.concatenate([[np.cos(angle / 2)], axis * np.sin(angle / 2)])
        self.goal = quat_mul(delta, obj_quat)
        return angle

    def update_goal(self, obj_quat) -> bool:
        """Success when within the threshold: count it and draw the next goal (resample_goal_on_success)."""
        if self.goal is None:
            self.sample_goal(obj_quat)
            return False
        if rotation_angle(self.goal, obj_quat) < self.success_rad:
            self.successes += 1
            if self.final is not None and rotation_angle(self.final, obj_quat) < self.success_rad:
                self.final_reached, self.goal, self.plan_n = True, self.final.copy(), 0
                return True
            self.sample_goal(obj_quat)
            return True
        # the block went the other way: plan again from it, so no goal is further than training's
        if self.final is not None and rotation_angle(self.goal, obj_quat) > self.max_goal_rad + np.radians(5):
            self.sample_goal(obj_quat)
        return False

    def observation(self, obj_pos, obj_quat, goal_quat=None):
        q = canonical(obj_quat)
        goal = self.goal if goal_quat is None else goal_quat
        err = shortest_rotation_vector(quat_mul(goal, quat_conj(q)))[0]
        obs = np.concatenate([self.history.reshape(-1), self.bps, obj_pos, q, err, self.gravity])
        return np.clip(obs, -self.clamp, self.clamp).astype(np.float32)

    def action_to_target(self, action, hold: bool = False):
        """apply_action_pipeline: [-1, 1] -> target range -> EMA -> speed cap (skipped while settling/holding)."""
        if not hold:
            a = np.clip(np.asarray(action, np.float64), -1.0, 1.0)
            raw = self.lower + 0.5 * (a + 1.0) * self.span
            smoothed = np.clip(self.alpha * raw + (1.0 - self.alpha) * self.target, self.lower, self.upper)
            speed = self.bundle.meta.get("max_target_speed_rad_s")
            if speed is not None:
                step = float(speed) * float(self.bundle.meta["policy_dt_s"])
                smoothed = self.target + np.clip(smoothed - self.target, -step, step)
            self.target = smoothed
        return self.target.copy()
