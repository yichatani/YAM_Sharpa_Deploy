#!/usr/bin/env python
"""Run the InHandSim2Real rotation policy on the real Sharpa Wave hand (palm up on its stand).

  conda activate foundationpose
  python scripts/sim2real/calib_tag.py                         # once per camera placement
  python scripts/sim2real/run_inhand_rotation.py               # DRY RUN: nothing is sent to the hand
  python scripts/sim2real/run_inhand_rotation.py --execute     # moves the hand (asks for MOVE first)

The 30 Hz loop (policy_dt of the bundle) does what the simulator does each step: measured joints
and last commanded target into the 4-frame history; goal check (success within 0.2 rad -> next
goal, 20-60 deg about a random axis); 253-D observation; actor; EMA target; command. The object pose
comes from perception.py (FoundationPose++ in a separate process) as T_palm_obj.

Keys (in the window):
  left/right click  object / background point for SAM        a  auto mask around the grasp pose
  s  start tracking on the mask    i  re-register    m  new mask
  h  open the hand to the pregrasp (place the block in the magenta outline)
  c  close to the grasp            p  run the policy (from a closed grasp, block tracked)
  space  HOLD (freeze)             g  new goal      o  back to pregrasp
  0  home: open the hand flat (all joints 0) from any state; stops a run (the block drops on the palm)
  q / Esc  quit: hold, then ZERO_FORCE (the hand goes limp) and control back to the Sharpa app
           (control source APP, or GLOVE if the glove had it; hand_release.py does only that)

--goal-ui: you choose the targets instead of random goals. A second window shows the block now and a copy to
turn (drag it, or the 90 deg buttons about the palm normal / thumb axis / finger axis). Turning it does nothing on
the hand: SEND or Enter sends it, then p starts the run (a target sent during a run replaces the current one). A target further than training's
largest goal (60 deg) is reached through equal steps of at most 60 deg along the shortest rotation, planned
again from the block after each step. Reached (within the trained success threshold, 11.5 deg): the hand holds,
and the next SEND continues from there (no p needed).

The palm frame comes from the live stand tag (perception.py), so the stand may be moved between
runs; 'p' needs the tag to have been seen in this session. During a run the palm frame is frozen.

The policy stops itself (HOLD) when the tracker is lost (5 failed frames in a row), the block left the hand
(object_escape_m from where the run started), or - only with --palm-contact-stop - lies on the palm (gap < palm_contact_gap_m,
the simulator's drop; without it the contact is only printed and the run goes on). The stand tag only
checks the palm frame, which stays frozen during a run: a tag more than --max-tag-dev-mm off it is printed
(and logged as tag_dev) and stops the run only with --tag-stop.
Every pose is checked against the depth image of its frame (perception.depth_fit; shown and logged).
During a run, a pose failing that check or putting the block inside the palm is a tracking error and is
skipped like a lost frame: the policy keeps the last good pose, as with the pose delays and dropouts
it was trained with. An old pose does not stop a run (the policy keeps the last good pose for as long as
it takes); --pose-timeout-s 0.35 (the oldest pose age seen in training) brings that stop back.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
import time
from multiprocessing import shared_memory
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import perception as P  # noqa: E402
from inhand_policy import (Bundle, InHandController, NumpyActor, canonical, quat_conj, quat_from_matrix,  # noqa: E402
                           quat_mul, rotation_angle, shortest_rotation_vector)

ROOT = HERE.parents[1]
FLEXION = ("_FE", "_PIP", "_DIP", "_IP")   # positive closes the hand (settle_bank_in_env.py)
# The 24 rotations that map a cube onto itself (signed permutation matrices, det +1). The tracker
# mesh and the simulator block share the same axis-aligned 38 mm cube frame, so relabelling the
# tracked frame by one of these changes nothing physical.
CUBE_SYMS = np.array([S for S in (np.diag(sg)[list(pm)] for pm in __import__("itertools").permutations(range(3))
                                  for sg in __import__("itertools").product((1, -1), repeat=3))
                      if np.linalg.det(S) > 0])
WIN = "InHand rotation (real)"
TWIN = "Target (drag the cube, SEND)"
TARGET_REACHED = "target reached - waiting for the next target"
HOME_SPEED_RAD_S = 1.0     # '0' (home) takes at least --move-s and moves no joint faster than this


# ----------------------------------------------------------------------------- drawing

FACE_BGR = {(0, 1): (40, 40, 235), (0, -1): (20, 20, 120), (1, 1): (40, 200, 40), (1, -1): (20, 100, 20),
            (2, 1): (235, 120, 30), (2, -1): (120, 60, 15)}     # +x/-x red, +y/-y green, +z/-z blue


def draw_axes(img, K, T_cam_obj, length, thick, tips=False):
    """x red, y green, z blue axes of a pose; thin with dots at the tips for a target."""
    pts = T_cam_obj[:3, 3][None] + length * T_cam_obj[:3, :3].T
    allp = np.vstack([T_cam_obj[:3, 3][None], pts])
    if (allp[:, 2] <= 0.01).any():
        return
    uv = (K @ allp.T).T
    uv = (uv[:, :2] / uv[:, 2:]).astype(int)
    for k, col in enumerate(((0, 0, 255), (0, 200, 0), (255, 80, 0))):
        cv2.line(img, tuple(uv[0]), tuple(uv[k + 1]), col, thick, cv2.LINE_AA)
        if tips:
            cv2.circle(img, tuple(uv[k + 1]), 4, col, -1, cv2.LINE_AA)


def draw_face_cube(img, centre, R_cam_obj, half_px, label):
    """A cube with coloured faces as the camera would see it (orthographic), so orientation reads at a
    glance even though the real block is symmetric."""
    cx, cy = centre
    corners = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], float)
    P = (R_cam_obj @ corners.T).T
    faces = []
    for k in range(3):
        for sgn in (-1, 1):
            n = sgn * R_cam_obj[:, k]
            if n[2] >= 0:                      # facing away from the camera
                continue
            idx = [i for i in range(8) if np.sign(corners[i, k]) == sgn]
            quad = P[idx][[0, 1, 3, 2]]
            shade = 0.45 + 0.55 * min(1.0, -n[2])
            col = tuple(int(c * shade) for c in FACE_BGR[(k, sgn)])
            faces.append((quad[:, 2].mean(), quad, col))
    for _, quad, col in sorted(faces, key=lambda f: -f[0]):
        pts = np.stack([cx + half_px * quad[:, 0], cy + half_px * quad[:, 1]], 1).astype(np.int32)
        cv2.fillConvexPoly(img, pts, col, cv2.LINE_AA)
        cv2.polylines(img, [pts], True, (20, 20, 20), 1, cv2.LINE_AA)
    cv2.putText(img, label, (int(cx - half_px * 1.6), int(cy + half_px * 2.1)), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                (255, 255, 255), 1, cv2.LINE_AA)


def rotmat(axis, angle):
    """Rotation matrix about a unit axis (right hand rule), angle in rad."""
    a = np.asarray(axis, np.float64)
    a = a / max(np.linalg.norm(a), 1e-12)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * K @ K


def rot_angle_deg(Ra, Rb):
    return float(np.degrees(np.arccos(np.clip((np.trace(Ra.T @ Rb) - 1) / 2, -1, 1))))


class TargetPicker:
    """--goal-ui: a window with the block as the camera sees it ("block now") and a copy to turn into the
    target: drag it with the left button (free rotation, as seen by the camera), or the buttons (90 deg about
    the palm normal, the thumb axis, the finger axis); "reset" copies the block again. Turning it changes
    nothing on the hand: only SEND (or Enter) sends it. The target is kept in the tracked mesh frame (before the cube relabelling), so relabelling the
    tracked frame changes neither it nor the rotation still to go."""
    W, H = 460, 398
    TARGET_C, NOW_C, HALF = (345, 105), (115, 105), 48
    BUTTONS = [("palm normal -90", ("x", -90)), ("thumb axis -90", ("y", -90)), ("finger axis -90", ("z", -90)),
               ("palm normal +90", ("x", 90)), ("thumb axis +90", ("y", 90)), ("finger axis +90", ("z", 90))]
    AXES = {"x": (1, 0, 0), "y": (0, 1, 0), "z": (0, 0, 1)}

    def __init__(self, max_goal_deg):
        self.max_goal_deg = float(max_goal_deg)
        self.R = None                 # target orientation (palm frame, tracked mesh axes)
        self.R_now = None             # the block now, same frame
        self.Rc = np.eye(3)           # camera <- palm rotation, for drawing and dragging
        self.drag = None
        self.send = False             # set by SEND / Enter; the run loop clears it
        self.rects = []

    def action(self, a):
        if a == "send":
            self.send = self.R is not None
        elif a == "reset":
            if self.R_now is not None:
                self.R = self.R_now.copy()
        else:
            if self.R is None and self.R_now is not None:
                self.R = self.R_now.copy()
            if self.R is not None:
                axis, deg = a
                self.R = rotmat(self.AXES[axis], np.radians(deg)) @ self.R

    def on_mouse(self, ev, x, y, flags, *_):
        if ev == cv2.EVENT_LBUTTONDOWN:
            for x0, y0, x1, y1, a in self.rects:
                if x0 <= x <= x1 and y0 <= y <= y1:
                    self.action(a)
                    return
            if x > self.W // 2 - 20 and y < 225:
                if self.R is None and self.R_now is not None:
                    self.R = self.R_now.copy()
                self.drag = (x, y)
        elif ev == cv2.EVENT_MOUSEMOVE and self.drag is not None and self.R is not None:
            dx, dy = x - self.drag[0], y - self.drag[1]
            self.drag = (x, y)
            w = np.array([dy, -dx, 0.0]) / (1.6 * self.HALF)       # camera frame: x right, y down, z forward
            if np.linalg.norm(w) > 0:
                self.R = self.Rc.T @ rotmat(w, np.linalg.norm(w)) @ self.Rc @ self.R
        elif ev == cv2.EVENT_LBUTTONUP:
            self.drag = None

    def observe(self, R_cam_palm, R_now):
        """Every loop, before the keys: the camera view and the block (None while not tracked). The target
        starts as a copy of the block the first time it is seen."""
        if abs(np.linalg.det(R_cam_palm) - 1) < 0.1:
            self.Rc = R_cam_palm
        self.R_now = R_now
        if self.R is None and R_now is not None:
            self.R = R_now.copy()

    def render(self, sym, status):
        R_now = self.R_now
        img = np.full((self.H, self.W, 3), 45, np.uint8)
        if R_now is not None:
            draw_face_cube(img, self.NOW_C, self.Rc @ R_now @ sym, self.HALF, "block now")
        if self.R is not None:
            draw_face_cube(img, self.TARGET_C, self.Rc @ self.R @ sym, self.HALF, "target (drag)")
        lines = ["drag the right cube to turn it (seen as from the camera)"]
        if R_now is not None and self.R is not None:
            ang = rot_angle_deg(R_now, self.R)
            n = max(1, int(np.ceil(ang / self.max_goal_deg - 1e-9)))
            lines.append(f"target {ang:.0f} deg from the block: " + (
                f"{n} steps of {ang / n:.0f} deg (max {self.max_goal_deg:.0f})" if n > 1 else "one step"))
        lines.append(status)
        for i, txt in enumerate(lines):
            cv2.putText(img, txt, (8, 238 + 18 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
        self.rects = []
        bw = (self.W - 4 * 4) // 3
        for i, (label, a) in enumerate(self.BUTTONS):
            x0, y0 = 4 + (i % 3) * (bw + 4), 292 + (i // 3) * 34
            self.rects.append((x0, y0, x0 + bw, y0 + 30, a))
        self.rects.append((4, 362, self.W // 2 - 2, 394, "reset"))
        self.rects.append((self.W // 2 + 2, 362, self.W - 4, 394, "send"))
        names = [b[0] for b in self.BUTTONS] + ["reset to the block", "SEND (Enter)"]
        for (x0, y0, x1, y1, a), label in zip(self.rects, names):
            cv2.rectangle(img, (x0, y0), (x1, y1), (40, 150, 40) if a == "send" else (90, 90, 90), -1)
            cv2.putText(img, label, (x0 + 6, y0 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1,
                        cv2.LINE_AA)
        return img


# ----------------------------------------------------------------------------- hands


class CommandGuard:
    """Last check before a command reaches the hand, independent of the control logic: finite, within the
    joint limits (small overshoot is clipped, a gross one is a bug and stops the program) and no larger
    per-step jump than the loop allows."""
    limits = None
    max_step = None
    last = None

    def set_guard(self, lower, upper, max_step):
        self.limits = (np.asarray(lower, np.float64), np.asarray(upper, np.float64))
        self.max_step = float(max_step)

    def checked(self, q):
        q = np.asarray(q, np.float64)
        if q.shape != (22,) or not np.isfinite(q).all():
            raise RuntimeError(f"refusing to send an invalid command: {q}")
        if self.limits is not None:
            lo, hi = self.limits
            over = np.maximum(lo - q, q - hi)
            if over.max() > 0.2:
                j = int(np.argmax(over))
                raise RuntimeError(f"refusing to send joint {j} = {q[j]:.3f} rad, {over[j]:.2f} rad outside its limits")
            q = np.clip(q, lo, hi)
            if self.last is not None and np.abs(q - self.last).max() > self.max_step + 1e-6:
                j = int(np.argmax(np.abs(q - self.last)))
                print(f"[guard] joint {j} asked to jump {q[j] - self.last[j]:+.3f} rad in one step; "
                      f"limited to {self.max_step:g}", flush=True)
                q = self.last + np.clip(q - self.last, -self.max_step, self.max_step)
        return q


class SharpaHand(CommandGuard):
    """Sharpa Wave over the SDK. Nothing is commanded until enable(); dry runs never call it."""

    def __init__(self, serial=None, speed=0.5, current=0.3):
        sys.path.insert(0, "/opt/sharpa-wave-sdk/python")
        import sharpa
        self.sdk = sharpa
        self.manager = sharpa.SharpaWaveManager.get_instance()
        time.sleep(2)
        sns = list(self.manager.get_all_device_sn())
        if not sns:
            raise RuntimeError("no Sharpa hand found (power / network?)")
        sn = serial or sns[0]
        if sn not in sns:
            raise RuntimeError(f"hand {sn} not found; found {sns}")
        cfg = sharpa.SharpaWaveConfig()
        cfg.disable_tactile = True
        self.wave = self.manager.connect(sn, cfg)
        if not self.wave.start():
            raise RuntimeError("hand failed to start")
        t0 = time.monotonic()
        while not self.wave.is_hand_ready():
            if time.monotonic() - t0 > 10:
                raise TimeoutError("hand not ready")
            time.sleep(0.1)
        self.sn, self.speed, self.current = sn, speed, current
        self.enabled = False
        self.old = None
        self.old_source = None
        print(f"[hand] {sn} ready (read only)")

    def _check(self, err, what):
        if err.code != 0:
            raise RuntimeError(f"{what}: code={err.code} {err.message}")

    def read(self):
        q = np.asarray(self.wave.get_states().angles, np.float64)
        if q.shape != (22,) or not np.isfinite(q).all():
            raise RuntimeError("invalid joint state")
        return q

    def enable(self):
        if self.enabled:
            return
        err, s = self.wave.get_speed_coeff()
        self._check(err, "get_speed_coeff")
        err, c = self.wave.get_current_coeff()
        self._check(err, "get_current_coeff")
        self.old = (s, c)
        err, src = self.wave.get_control_source()
        self.old_source = src if err.code == 0 else None
        self._check(self.wave.set_speed_coeff(self.speed), "set_speed_coeff")
        self._check(self.wave.set_current_coeff(self.current), "set_current_coeff")
        self._check(self.wave.set_control_source(self.sdk.ControlSource.SDK), "set_control_source")
        self._check(self.wave.set_control_mode(self.sdk.ControlMode.POSITION), "set_control_mode")
        self.enabled = True
        self.hold_here()
        print(f"[hand] enabled: POSITION, speed {self.speed}, current {self.current}")

    def send(self, q):
        if self.enabled:
            q = self.checked(q)
            self._check(self.wave.set_joint_position([float(v) for v in q]), "set_joint_position")
            self.last = q

    def hold_here(self):
        """Command the measured position as is (no guard: fingers pushed past the model limits by the block
        must not be yanked back when enabling or before going limp)."""
        q = self.read()
        self._check(self.wave.set_joint_position([float(v) for v in q]), "set_joint_position")
        self.last = q

    def close(self):
        try:
            if self.enabled:
                self.hold_here()
                time.sleep(0.3)
                self._check(self.wave.set_control_mode(self.sdk.ControlMode.ZERO_FORCE), "ZERO_FORCE")
                if self.old:
                    self.wave.set_speed_coeff(self.old[0])
                    self.wave.set_current_coeff(self.old[1])
                # hand control back: the hand drops packets from any other source, so a source left at SDK
                # locks out the Sharpa app (APP) and the glove. Back to APP/GLOVE if one had it, else APP.
                cs = self.sdk.ControlSource
                back = self.old_source if self.old_source in (cs.APP, cs.GLOVE) else cs.APP
                err = self.wave.set_control_source(back)
                print(f"[hand] ZERO_FORCE, coefficients restored, control source -> {back.name}"
                      + ("" if err.code == 0 else f" FAILED ({err.message})"))
        finally:
            try:
                self.wave.stop()
            finally:
                self.manager.disconnect_all()


class SimHand(CommandGuard):
    """--no-hand: joints follow the command with a 50 ms lag, for plumbing tests."""

    def __init__(self, q0):
        self.q = np.asarray(q0, np.float64).copy()
        self.cmd = self.q.copy()
        self.enabled = False
        self.t = time.monotonic()

    def read(self):
        now = time.monotonic()
        self.q += (self.cmd - self.q) * (1 - np.exp(-(now - self.t) / 0.05))
        self.t = now
        return self.q.copy()

    def enable(self):
        self.enabled = True

    def send(self, q):
        self.cmd = self.last = self.checked(q).copy()

    def close(self):
        pass


# ----------------------------------------------------------------------------- main


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bundle", default=str(ROOT / "data/policies/inhand_sim2real_v3"))
    ap.add_argument("--calib", default=str(ROOT / "data/calib/cam_palm.json"))
    ap.add_argument("--mesh", default=str(ROOT / "data/objects/block/mesh/model.obj"))
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--camera-serial", default=None)
    ap.add_argument("--hand-serial", default=None)
    ap.add_argument("--execute", action="store_true", help="command the hand (default: dry run)")
    ap.add_argument("--no-hand", action="store_true", help="simulated joints (no SDK), for testing")
    ap.add_argument("--speed-coeff", type=float, default=0.5)
    ap.add_argument("--current-coeff", type=float, default=0.3)
    ap.add_argument("--grasp-row", type=int, default=None, help="bank row of the initial grasp")
    ap.add_argument("--list-grasps", action="store_true")
    ap.add_argument("--pregrasp-open-rad", type=float, default=0.5, help="opening of flexion joints")
    ap.add_argument("--move-s", type=float, default=2.0, help="duration of pregrasp/close moves")
    ap.add_argument("--max-step-rad", type=float, default=0.25, help="per-step command change limit")
    # Age of the pose the actor saw in training (delay 0-6 steps, update every 1-3 steps, 3 % dropout holds,
    # replayed): p50 133, p99 267, p99.9 333, p99.99 367 ms. Real runs 2026-12-15/16: p50 154, p99 270,
    # max 321 ms. Off by default (the user's choice): a run keeps the last good pose however old it gets.
    ap.add_argument("--pose-timeout-s", type=float, default=0.0,
                    help="0 = off (default). >0: the newest usable pose must be younger than this "
                         "(a run stops, 'p' is refused)")
    ap.add_argument("--track-iter", type=int, default=2,
                    help="FoundationPose refinement passes per tracked frame (its own default; 3 is ~1/3 slower)")
    ap.add_argument("--max-tag-dev-mm", type=float, default=8.0)
    ap.add_argument("--max-grasp-dev-mm", type=float, default=25.0,
                    help="refuse 'p' if the block is further than this from the grasp's object position")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--log", default=None, help="npz log (default data/logs/inhand_<time>.npz)")
    ap.add_argument("--no-display", action="store_true", help="no window (use with --script)")
    ap.add_argument("--points", default="", help="'x,y;x,y' object clicks for SAM at start (tests)")
    ap.add_argument("--tag-stop", action="store_true",
                    help="stop a run when the stand tag is more than --max-tag-dev-mm off the frozen palm frame. "
                         "Off by default: the frame stays frozen and the deviation is only printed and logged")
    ap.add_argument("--palm-contact-stop", action="store_true",
                    help="stop a run when the block lies on the palm (the simulator's drop). Off by default: the "
                         "run goes on and the contact is only printed")
    ap.add_argument("--ignore-palm-contact", action="store_true", help=argparse.SUPPRESS)  # old flag, now the default
    ap.add_argument("--confirm-poses", type=int, default=2,
                    help="the 'block left the hand' stop (and 'block on the palm' with --palm-contact-stop) needs "
                         "this many tracker poses in a row showing it (one bad pose is ~0.1 s; 1 = stop on the first)")
    ap.add_argument("--depth-min-match", type=float, default=0.15,
                    help="depth check: a pose is bad when fewer of the visible block-surface samples than this "
                         "agree with the depth image (within 8 mm) ...")
    ap.add_argument("--depth-max-thru", type=float, default=0.4,
                    help="... or more than this see through it (the block is not where the tracker says)")
    ap.add_argument("--no-depth-skip", action="store_true",
                    help="use every tracked pose in a run (default: during a run, a pose failing the depth check or "
                         "with the block inside the palm is skipped like a lost frame - the policy keeps the last "
                         "good pose (a run ends on it only with --pose-timeout-s); on real depth 5 mm pose errors are "
                         "never flagged, 10 mm ~25 %% of poses, 30 mm ~90 %%)")
    ap.add_argument("--max-palm-depth-mm", type=float, default=8.0,
                    help="a pose with the block further into the palm than this is a tracking error, not a drop")
    ap.add_argument("--goal-axis", default=None,
                    help="continuous rotation instead of random goals: palm-frame axis x/-x (palm normal, up), "
                         "y/-y (thumb side), z/-z (toward the fingertips), or 'ax,ay,az'; the block turns "
                         "counter-clockwise seen from the axis tip (right hand rule). 'r' reverses it in a run")
    ap.add_argument("--goal-ui", action="store_true",
                    help="pick each target orientation in a window (turn a copy of the block, then SEND / Enter) instead "
                         "of random goals; a target further than training's largest goal (60 deg) is reached in equal "
                         "steps of at most that, planned again from the block after each; on reaching it the hand "
                         "holds until the next target is sent")
    ap.add_argument("--goal-step-deg", type=float, default=30.0,
                    help="with --goal-axis: rotation per goal (training drew 20-60 deg goals)")
    ap.add_argument("--max-speed", type=float, default=None,
                    help="cap on how fast the commanded joint targets may move, rad/s (default: the bundle's, as "
                         "trained: 2.5 for ep3000/ep13727, 0.83 from the speed-capped retraining on). Lower = slower "
                         "hand, but the policy was trained at the bundle's cap")
    ap.add_argument("--no-cube-symmetry", action="store_true",
                    help="use the tracked block frame as is (default: relabel it, by one of the cube's 24 "
                         "symmetries chosen when 'p' starts a run, to the one nearest the grasp's orientation)")
    ap.add_argument("--script", default="", help="timed keys for tests, e.g. 'a@3,s@6,h@8,c@11,p@14,q@24'")
    args = ap.parse_args()

    bundle = Bundle.load(args.bundle)
    if args.max_speed is not None:
        trained = bundle.meta.get("max_target_speed_rad_s")
        bundle.meta["max_target_speed_rad_s"] = float(args.max_speed)
        print(f"[speed] joint target speed cap {args.max_speed:g} rad/s (trained with {trained})")
    meta = bundle.meta
    if args.list_grasps:
        for s in sorted(set(meta["asset_scales"].values())):
            rows = bundle.grasp_rows(s)
            print(f"scale {s:.3f}: {len(rows)} rows, e.g. {rows[:12].tolist()}")
        print("default row:", bundle.default_grasp_row())
        return
    calib = json.loads(Path(args.calib).read_text())
    T_cam_palm = np.asarray(calib["T_cam_palm"])
    T_palm_tag = np.asarray(calib["T_palm_tag"])
    gap_off = float(calib.get("palm_gap_offset_m", 0.0))
    print(f"[calib] palm-normal correction {gap_off * 1000:+.1f} mm"
          + (f" ({calib['palm_gap_offset_note']})" if "palm_gap_offset_note" in calib else
             " (not measured: press 'z' with the block lying flat on the open palm)"))
    info = Path(args.mesh).parent / "info.json"
    ext = json.loads(info.read_text())["extents_m"] if info.exists() else [0.038] * 3
    half = float(np.mean(ext)) / 2
    joint_names = meta["joint_names"]
    flex = np.array([n.endswith(FLEXION) for n in joint_names])

    row = bundle.default_grasp_row() if args.grasp_row is None else args.grasp_row
    grasp = bundle.grasp(row)
    lo, hi = bundle.lower, bundle.upper
    q_grasp = np.clip(grasp["joint_target"], lo, hi)
    q_pre = np.clip(q_grasp - args.pregrasp_open_rad * flex, lo, hi)
    q_home = np.clip(np.zeros(len(joint_names)), lo, hi)   # '0': hand open flat (all joints 0, within limits)
    T_expected = np.eye(4)
    from inhand_policy import matrix_from_quat
    T_expected[:3, :3] = matrix_from_quat(grasp["obj_quat"])
    T_expected[:3, 3] = grasp["obj_pos"]
    R_grasp = T_expected[:3, :3]
    sym = np.eye(3)            # cube relabelling, re-chosen until a run starts, then fixed
    print(f"[grasp] row {row} ({grasp['object_id']}, scale {grasp['scale']}), block at "
          f"{np.round(grasp['obj_pos'] * 1000, 1)} mm in the palm frame, palm gap {grasp['palm_gap_mm']:.0f} mm")

    ctl = InHandController(bundle, seed=args.seed)
    AXES = {"x": (1, 0, 0), "y": (0, 1, 0), "z": (0, 0, 1)}
    goal_axis = None
    if args.goal_axis:
        axis_arg = args.goal_axis.strip().lower()
        goal_axis = (np.array(AXES[axis_arg.lstrip("+-")], float) * (-1 if axis_arg.startswith("-") else 1)
                     if axis_arg.lstrip("+-") in AXES else np.array([float(v) for v in axis_arg.split(",")]))
        goal_axis /= np.linalg.norm(goal_axis)
        g_lo, g_hi = bundle.meta["goal_angle_bin_edges_deg"][0], bundle.meta["goal_angle_bin_edges_deg"][-1]
        if not g_lo <= args.goal_step_deg <= g_hi:
            print(f"[goal] WARNING: step {args.goal_step_deg:g} deg is outside the trained goal range {g_lo:g}-{g_hi:g} deg")
        ctl.set_axis_goals(goal_axis, np.radians(args.goal_step_deg))
        print(f"[goal] continuous rotation about palm axis {np.round(goal_axis, 3)} in {args.goal_step_deg:g} deg steps")
    if args.goal_ui and args.goal_axis:
        raise SystemExit("--goal-ui and --goal-axis are two ways of choosing goals: use one")
    picker = TargetPicker(np.degrees(ctl.max_goal_rad)) if args.goal_ui else None
    sent = None               # --goal-ui: the target sent last (palm frame, tracked mesh axes)
    turned = 0.0              # measured rotation about the goal axis during the current run (deg)
    q_turn = None
    actor = NumpyActor(bundle)
    dt = float(meta["policy_dt_s"])
    settle_steps = int(meta["settle_steps"])
    gap_min = meta["palm_contact_gap_m"]
    palm_surface = float(meta["palm_surface_height_m"])
    escape = float(meta["object_escape_m"])

    # ---- hand
    if args.no_hand:
        hand = SimHand(q_pre)
        mode_txt = "SIM HAND"
    else:
        hand = SharpaHand(args.hand_serial, args.speed_coeff, args.current_coeff)
        mode_txt = "EXECUTE" if args.execute else "DRY RUN (nothing sent)"
    hand.set_guard(bundle.lower, bundle.upper, args.max_step_rad)
    if args.execute and not args.no_hand:
        print("\nWARNING: the physical hand will move. Keep clear of the fingers.")
        if input("Type MOVE to continue: ").strip() != "MOVE":
            hand.close()
            raise SystemExit("cancelled")
    commanding = args.execute or args.no_hand

    # ---- perception process
    ctx = mp.get_context("spawn")
    shm = shared_memory.SharedMemory(create=True, size=args.width * args.height * 3)
    state = ctx.Array("d", P.STATE_SIZE)
    cmd_q = ctx.Queue()
    pcfg = dict(width=args.width, height=args.height, serial=args.camera_serial, mesh=args.mesh,
                T_cam_palm=T_cam_palm.tolist(), T_palm_tag=T_palm_tag.tolist(), object_half_size_m=half,
                tag_id=calib["tag"]["id"], tag_size_m=calib["tag"]["size_m"], track_iter=args.track_iter,
                palm_gap_offset_m=gap_off)
    proc = ctx.Process(target=P.worker, args=(pcfg, shm.name, state, cmd_q), daemon=True)
    proc.start()
    cmd_q.put(("expected", T_expected))
    for pt in [p for p in args.points.split(";") if p.strip()]:
        x, y = (float(v) for v in pt.split(","))
        cmd_q.put(("click", x, y, True))
    preview = np.ndarray((args.height, args.width, 3), np.uint8, buffer=shm.buf)

    script = [(k.split("@")[0].replace("space", " "), float(k.split("@")[1])) for k in args.script.split(",") if k]
    if not args.no_display:
        cv2.namedWindow(WIN, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(WIN, lambda ev, x, y, *_: cmd_q.put(("click", x, y, ev == cv2.EVENT_LBUTTONDOWN))
                             if ev in (cv2.EVENT_LBUTTONDOWN, cv2.EVENT_RBUTTONDOWN) else None)
        if picker is not None:
            cv2.namedWindow(TWIN, cv2.WINDOW_AUTOSIZE)
            cv2.setMouseCallback(TWIN, picker.on_mouse)

    log = {k: [] for k in ("t", "state", "q", "cmd", "pose", "pose_age", "goal", "obs", "action", "successes",
                           "sym", "depth_fit", "pose_used", "skip_n", "final", "tag_dev")}
    # pose: the newest tracked frame as is; pose_used: the one in use (a run skips poses failing the depth check
    # or inside the palm); sym: cube relabelling (obs use pose_used @ sym); depth_fit: (match, see-through,
    # samples) of the newest pose; skip_n: poses skipped in a row; tag_dev: (mm, deg, age s) of the stand tag
    # against the palm frame (frozen during a run)
    phase, reason = "IDLE", ""
    move = None              # (q_from, q_to, t0, duration, next_phase)
    cmd = None               # last command sent (or that would be sent)
    settle_left = 0
    start_pos = None
    palm_n = esc_n = 0       # consecutive new poses with the block on the palm / out of the hand
    tag_warned = False       # this run already printed a tag deviation over --max-tag-dev-mm
    skip_n, skip_why = 0, ""  # consecutive poses skipped in a run (depth check / inside the palm), and why
    T_use, t_use = np.eye(4), 0.0   # the pose in use and the capture time of its frame
    t_next = t_start = time.perf_counter()
    vis = None
    note = ""                # last refusal of 'p', shown in the window
    zcal = None              # 'z': gaps of the block lying on the open palm, one per new pose
    last_frame_t = 0.0
    palm_locked = False      # palm frame frozen in perception (during RUN)
    try:
        while True:
            # ---- inputs
            with state.get_lock():
                snap = np.array(state[:])
            status = int(snap[P.STATUS])
            T_raw = snap[P.POSE:P.POSE + 16].reshape(4, 4) if snap[P.SEQ] > 0 else np.eye(4)
            new_raw = snap[P.SEQ] > 0 and snap[P.T_FRAME] != last_frame_t
            last_frame_t = snap[P.T_FRAME]
            # depth check of the newest pose (perception.depth_fit); fewer than 15 samples: no verdict
            fit_m, fit_t, fit_k = snap[P.DEPTH_MATCH], snap[P.DEPTH_THRU], int(snap[P.DEPTH_N])
            fit_bad = status == 2 and fit_k >= 15 and (fit_m < args.depth_min_match or fit_t > args.depth_max_thru)
            fit_txt = (f"depth check {fit_m * 100:3.0f}% match, {fit_t * 100:3.0f}% see-through"
                       + (" BAD" if fit_bad else "") if fit_k >= 15 else "depth check: no data")
            raw_gap = T_raw[0, 3] - half * np.abs(T_raw[0, :3]).sum() - palm_surface
            # During a run, a pose that fails the depth check or puts the block inside the palm is a tracking
            # error: it is skipped like a lost frame, so the policy keeps the last good pose (as with the
            # delays and dropouts of training); only --pose-timeout-s (off by default) ends a run on it.
            new_pose = False
            if new_raw and phase == "RUN" and not args.no_depth_skip and (
                    fit_bad or raw_gap < -args.max_palm_depth_mm / 1000):
                skip_n += 1
                skip_why = "depth check" if fit_bad else f"block {-raw_gap * 1000:.0f} mm inside the palm"
                print(f"[run] pose skipped ({skip_why}; {fit_txt}) - {skip_n} in a row", flush=True)
            elif new_raw:
                skip_n, T_use, t_use, new_pose = 0, T_raw, snap[P.T_FRAME], True
            T_palm_obj = T_use
            pose_age = time.time() - t_use if t_use > 0 else np.inf
            tracking = status == 2 and np.isfinite(pose_age) and (
                args.pose_timeout_s <= 0 or pose_age < args.pose_timeout_s)
            # which face is up does not matter for a cube: until a run starts, relabel the tracked frame
            # to the symmetric orientation nearest the grasp's; keep that relabelling during the run
            R_raw = T_palm_obj[:3, :3]
            if phase != "RUN" and tracking and not args.no_cube_symmetry:
                tr = np.einsum("ij,nik,jk->n", R_grasp, np.einsum("ij,njk->nik", R_raw, CUBE_SYMS), np.eye(3))
                sym = CUBE_SYMS[int(np.argmax(tr))]
            R_obj = R_raw @ sym
            if picker is not None:
                picker.observe(snap[P.CAM_PALM:P.CAM_PALM + 16].reshape(4, 4)[:3, :3], R_raw if tracking else None)
            orient_off = np.degrees(np.arccos(np.clip((np.trace(R_grasp.T @ R_obj) - 1) / 2, -1, 1)))
            obj_pos, obj_quat = T_palm_obj[:3, 3].copy(), quat_from_matrix(R_obj)
            tag_dev = snap[P.TAG_DEV_MM]
            palm_live = snap[P.PALM_LIVE] > 0          # palm located from the live stand tag this session
            tag_age = time.time() - snap[P.TAG_T] if snap[P.TAG_T] > 0 else np.inf
            camera_ok = palm_live and 0 <= tag_dev <= args.max_tag_dev_mm
            q = hand.read()
            if cmd is None:
                cmd = q.copy()
            lowest = obj_pos[0] - half * np.abs(T_palm_obj[0, :3]).sum()
            palm_gap = lowest - palm_surface
            if zcal is not None and new_pose:
                flat = np.abs(T_palm_obj[0, :3]).max()     # one face axis along the palm normal
                if not tracking or phase == "RUN":
                    zcal, note = None, "z: stopped (tracking lost)"
                elif flat < np.cos(np.radians(12)):
                    zcal, note = None, (f"z: block is tilted {np.degrees(np.arccos(min(flat, 1))):.0f} deg - "
                                        "lay it flat on the palm, one face down")
                else:
                    zcal.append(palm_gap)
                    if len(zcal) >= 20:
                        g = np.asarray(zcal)
                        spread = (np.percentile(g, 90) - np.percentile(g, 10)) * 1000
                        if spread > 3.0:
                            note = f"z: block moved ({spread:.1f} mm spread) - hold it still and press z again"
                        else:
                            meas = float(np.median(g))
                            gap_off += meas
                            cmd_q.put(("palm_offset", gap_off))
                            stamp = time.strftime("%Y-%m-%d %H:%M")
                            calib = json.loads(Path(args.calib).read_text())
                            calib["palm_gap_offset_m"] = gap_off
                            calib["palm_gap_offset_note"] = (f"{stamp}: block lying flat on the open palm read "
                                                             f"{meas * 1000:+.1f} mm, true 0 (sim palm surface)")
                            Path(args.calib).write_text(json.dumps(calib, indent=2))
                            note = (f"z: block on the palm read {meas * 1000:+.1f} mm -> palm-normal correction "
                                    f"now {gap_off * 1000:+.1f} mm (saved)")
                        print(f"[calib] {note}")
                        zcal = None

            # ---- keys
            key = -1 if args.no_display else cv2.waitKey(1) & 0xFF
            if script and time.perf_counter() - t_start >= script[0][1]:
                name = script.pop(0)[0]
                print(f"[script] {name!r}")
                if name.startswith("ui:") and picker is not None:      # tests: ui:send, ui:reset, ui:x+90 ...
                    a = name[3:]
                    picker.action(a if a in ("send", "reset") else (a[0], float(a[1:])))
                else:
                    key = ord(name[0])
            if key in (ord("q"), 27):
                break
            if key in (10, 13) and picker is not None:
                picker.action("send")
            resume = False            # a target sent while holding at the last one: run on toward it
            if picker is not None and picker.send:
                picker.send = False
                sent = picker.R.copy()
                ang = rot_angle_deg(R_raw, sent)
                if phase == "RUN":
                    ctl.set_final(quat_from_matrix(sent @ sym))
                    ctl.sample_goal(obj_quat)
                    print(f"[target] new target {ang:.0f} deg from the block: {ctl.plan_n} step(s)", flush=True)
                elif phase == "HOLD" and reason == TARGET_REACHED:
                    if np.radians(ang) < ctl.success_rad:
                        print(f"[target] the block is already there ({ang:.0f} deg, success within "
                              f"{np.degrees(ctl.success_rad):.1f}) - still holding", flush=True)
                    else:
                        resume = True
                else:
                    print(f"[target] target set ({ang:.0f} deg from the block now) - p starts the run", flush=True)
            if key == ord("s"):
                cmd_q.put(("start",))
            elif key == ord("a"):
                cmd_q.put(("auto",))
            elif key == ord("m"):
                cmd_q.put(("remask",))
            elif key == ord("i"):
                cmd_q.put(("reregister",))
            elif key == ord(" "):
                phase, reason, move = "HOLD", "space", None
            elif key == ord("z"):
                if phase == "RUN":
                    note = "z: not during a run"
                elif not tracking:
                    note = "z: track the block first (lying flat on the open palm)"
                else:
                    zcal, note = [], "z: measuring - keep the block still on the palm"
            elif key == ord("r") and goal_axis is not None:
                goal_axis = -goal_axis                       # reverse; the next goal starts from the block
                ctl.set_axis_goals(goal_axis, np.radians(args.goal_step_deg))
                if phase == "RUN":
                    ctl.goal = None
                    ctl.sample_goal(obj_quat)
                print(f"[goal] direction reversed: axis {np.round(goal_axis, 3)}", flush=True)
            elif key == ord("g") and phase == "RUN":
                ctl.sample_goal(obj_quat)
            elif key in (ord("h"), ord("o")):
                if commanding:
                    hand.enable()
                move = (q.copy() if phase == "IDLE" else cmd.copy(), q_pre, time.perf_counter(), args.move_s, "OPEN")
                phase = "MOVING"
            elif key == ord("0"):
                # home: open flat from wherever the hand is (a run stops; palm up, the block lands on the palm)
                if commanding:
                    hand.enable()
                if phase == "RUN":
                    print(f"[run] stopped for home; {ctl.successes} goals reached", flush=True)
                q_from = q.copy() if phase == "IDLE" else cmd.copy()
                dur = max(args.move_s, float(np.abs(q_home - q_from).max()) / HOME_SPEED_RAD_S)
                move, phase, reason = (q_from, q_home, time.perf_counter(), dur, "HOME"), "MOVING", ""
                print(f"[home] opening the hand flat over {dur:.1f} s", flush=True)
            elif key == ord("c") and phase in ("OPEN", "HOLD"):
                move = (cmd.copy(), q_grasp, time.perf_counter(), args.move_s, "GRASPED")
                phase = "MOVING"
            elif key == ord("c") and phase == "HOME":
                note = "c: from home press h first (pregrasp), place the block, then c"
            elif key == ord("p") or resume:
                dev = np.linalg.norm(obj_pos - grasp["obj_pos"]) * 1000
                if phase not in ("GRASPED", "HOLD"):
                    note = "p refused: close the grasp first ('h', place the block, 'c')"
                elif not tracking:
                    note = (f"p refused: need tracking (status {P.STATUS_NAMES.get(status)}, "
                            f"pose age {pose_age:.2f} s)")
                elif not palm_live:
                    note = "p refused: stand tag not seen yet (keep it visible for a second)"
                elif not camera_ok:
                    note = f"p refused: stand tag measurements disagree ({tag_dev:.1f} mm)"
                elif dev > args.max_grasp_dev_mm and not resume:
                    note = f"p refused: block is {dev:.0f} mm from the grasp pose (limit {args.max_grasp_dev_mm:g})"
                elif picker is not None and sent is None:
                    note = "p refused: pick a target first (turn the cube in the target window)"
                else:
                    note = ""
                if note and resume:
                    note = note.replace("p refused", "target not started")
                if note:
                    print(f"[run] {note}", flush=True)
                else:
                    ctl.reset(q, cmd)                 # history = the state the policy starts from
                    if picker is not None:
                        ctl.set_final(quat_from_matrix(sent @ sym))
                    ctl.sample_goal(obj_quat)
                    settle_left, start_pos = settle_steps, obj_pos.copy()
                    palm_n = esc_n = skip_n = 0
                    tag_warned = False
                    turned, q_turn = 0.0, obj_quat.copy()
                    phase, reason = "RUN", ""
                    print(f"[run] policy started; goal {np.degrees(rotation_angle(ctl.goal, obj_quat)):.0f} deg away"
                          + (f" (target {np.degrees(rotation_angle(ctl.final, obj_quat)):.0f} deg away, "
                             f"{ctl.plan_n} step(s))" if ctl.final is not None else ""), flush=True)

            # the palm frame stays fixed during a policy run (the tag then only checks it)
            if (phase == "RUN") != palm_locked:
                palm_locked = phase == "RUN"
                cmd_q.put(("palm_lock", palm_locked))

            # ---- control
            obs = act = None
            if phase == "MOVING":
                q0, q1, t0, dur, nxt = move
                a = min(1.0, (time.perf_counter() - t0) / dur)
                cmd = (1 - a) * q0 + a * q1
                if a >= 1.0:
                    phase = nxt
            elif phase == "RUN":
                stop = None
                if new_pose and tracking:       # count tracker poses, not control steps (30 Hz vs ~10 Hz)
                    left_hand = np.linalg.norm(obj_pos - start_pos) > escape
                    # a block deep inside the palm is impossible (only seen here with --no-depth-skip)
                    deep = palm_gap < -args.max_palm_depth_mm / 1000
                    low = gap_min is not None and palm_gap < float(gap_min) and not deep
                    esc_n, palm_n = (esc_n + 1) * left_hand, (palm_n + 1) * low
                    if low and palm_n == args.confirm_poses and not args.palm_contact_stop:
                        print(f"[run] block on the palm (gap {palm_gap * 1000:.0f} mm, {palm_n} poses in a row; "
                              f"{fit_txt}) - running on (no palm stop)", flush=True)
                    low = low and args.palm_contact_stop
                    if (left_hand and esc_n < args.confirm_poses) or (low and palm_n < args.confirm_poses):
                        print(f"[run] one pose says {'out of the hand' if left_hand else 'on the palm'} "
                              f"(gap {palm_gap * 1000:.0f} mm, {np.linalg.norm(obj_pos - start_pos) * 1000:.0f} mm "
                              f"from start; {fit_txt}) - waiting for the next pose", flush=True)
                if not tracking:
                    stop = (f"pose {f'{pose_age:.2f} s old' if status == 2 else P.STATUS_NAMES.get(status)}"
                            + (f" - the last {skip_n} poses were skipped ({skip_why}): the tracker is off the block, "
                               f"press i to re-register" if skip_n else ""))
                elif not camera_ok and args.tag_stop:
                    stop = f"stand or camera moved (tag {tag_dev:.1f} mm off)"
                elif esc_n >= args.confirm_poses:
                    stop = f"block left the hand ({esc_n} poses in a row; {fit_txt})"
                elif palm_n >= args.confirm_poses and args.palm_contact_stop:
                    stop = f"block on the palm (gap {palm_gap * 1000:.0f} mm, {palm_n} poses in a row; {fit_txt})"
                if not camera_ok and not tag_warned and not args.tag_stop:
                    tag_warned = True
                    print(f"[run] stand tag {tag_dev:.1f} mm / {snap[P.TAG_DEV_DEG]:.1f} deg off the frozen palm frame "
                          f"- running on (no tag stop; logged as tag_dev)", flush=True)
                if stop:
                    phase, reason = "HOLD", stop
                    print(f"[run] HOLD: {stop}; {ctl.successes} goals reached")
                else:
                    ctl.push(q)
                    if goal_axis is not None and new_pose and q_turn is not None:
                        # palm-frame rotation since the last pose, projected on the axis (the cube's symmetry
                        # relabelling is fixed during a run, so this is continuous)
                        dv = shortest_rotation_vector(quat_mul(obj_quat, quat_conj(q_turn)))[0]
                        turned += float(np.degrees(dv @ goal_axis))
                        q_turn = obj_quat.copy()
                    if ctl.update_goal(obj_quat):
                        print(f"[run] goal {ctl.successes} reached"
                              + (f"; turned {turned:.0f} deg about the axis" if goal_axis is not None else "")
                              + (f"; {ctl.plan_n} step(s) left to the target"
                                 if ctl.final is not None and not ctl.final_reached else ""), flush=True)
                    if ctl.final_reached:             # --goal-ui: hold the block there until the next target
                        phase, reason = "HOLD", TARGET_REACHED
                        print(f"[target] reached ({ctl.successes} goals) - holding; SEND the next target", flush=True)
                    else:
                        obs = ctl.observation(obj_pos, obj_quat)
                        act = actor(obs)
                        target = ctl.action_to_target(act, hold=settle_left > 0)
                        settle_left = max(0, settle_left - 1)
                        cmd = cmd + np.clip(target - cmd, -args.max_step_rad, args.max_step_rad)
                        cmd = np.clip(cmd, lo, hi)
                        ctl.target = cmd.copy()   # the history records what was actually commanded
            if commanding and phase != "IDLE":
                hand.send(cmd)

            # ---- log
            log["t"].append(time.time()); log["state"].append(phase); log["q"].append(q); log["cmd"].append(cmd)
            log["pose"].append(T_raw.copy()); log["pose_age"].append(pose_age)
            log["goal"].append(ctl.goal if ctl.goal is not None else np.full(4, np.nan))
            log["obs"].append(obs if obs is not None else np.full(253, np.nan, np.float32))
            log["action"].append(act if act is not None else np.full(22, np.nan))
            log["successes"].append(ctl.successes)
            log["sym"].append(sym.copy())
            log["depth_fit"].append((fit_m, fit_t, fit_k))
            log["pose_used"].append(T_use.copy()); log["skip_n"].append(skip_n)
            log["final"].append(ctl.final if ctl.final is not None else np.full(4, np.nan))
            log["tag_dev"].append((tag_dev, snap[P.TAG_DEV_DEG], tag_age))

            # ---- display
            vis = preview.copy()
            K_cam = snap[P.KMAT:P.KMAT + 9].reshape(3, 3)
            T_cam_palm_now = snap[P.CAM_PALM:P.CAM_PALM + 16].reshape(4, 4)
            if tracking and K_cam[2, 2] > 0:
                ref_R = matrix_from_quat(ctl.goal) if (ctl.goal is not None and phase in ("RUN", "HOLD")) else R_grasp
                ref_txt = "goal" if ref_R is not R_grasp else "grasp"
                T_now = np.eye(4)
                T_now[:3, :3], T_now[:3, 3] = R_obj, obj_pos
                T_ref = T_now.copy()
                T_ref[:3, :3] = ref_R
                draw_axes(vis, K_cam, T_cam_palm_now @ T_ref, 0.045, 1, tips=True)       # target: thin, dots
                draw_axes(vis, K_cam, T_cam_palm_now @ T_now, 0.035, 3)                  # now: thick
                if goal_axis is not None:                    # the rotation axis through the block, yellow
                    ends = np.array([obj_pos - 0.045 * goal_axis, obj_pos + 0.06 * goal_axis, np.zeros(3)])
                    ends = (T_cam_palm_now[:3, :3] @ ends[:2].T).T + T_cam_palm_now[:3, 3]
                    if (ends[:, 2] > 0.01).all():
                        uv = (K_cam @ ends.T).T
                        uv = (uv[:, :2] / uv[:, 2:]).astype(int)
                        cv2.arrowedLine(vis, tuple(uv[0]), tuple(uv[1]), (0, 230, 255), 2, cv2.LINE_AA, tipLength=0.2)
                h_, w_ = vis.shape[:2]
                x0, y0 = w_ - 200, h_ - 110
                panel = vis[y0:h_ - 5, x0:w_ - 5]
                panel[:] = (panel * 0.35).astype(np.uint8)
                Rc = T_cam_palm_now[:3, :3]
                draw_face_cube(vis, (x0 + 48, y0 + 45), Rc @ R_obj, 22, "now")
                ang = np.degrees(rotation_angle(quat_from_matrix(ref_R), obj_quat))
                draw_face_cube(vis, (x0 + 145, y0 + 45), Rc @ ref_R, 22, f"{ref_txt} {ang:3.0f}deg")
            left = np.degrees(rotation_angle(ctl.goal, obj_quat)) if ctl.goal is not None else float("nan")
            lines = [f"{mode_txt} | {phase} {reason}",
                     f"pose {P.STATUS_NAMES.get(status, status)} {snap[P.FPS]:4.1f} Hz age {pose_age * 1000:4.0f} ms"
                     f" | tag " + (f"live, seen {min(tag_age, 99):2.0f} s ago, dev {tag_dev:3.1f} mm, "
                                   f"stand {snap[P.PALM_SHIFT_MM]:3.0f} mm from calib" + (" LOCKED" if palm_locked else "")
                                   if palm_live else "NOT SEEN YET (using the calibration file)"),
                     (f"block (palm) {np.round(obj_pos * 1000).astype(int)} mm, gap {palm_gap * 1000:4.0f} mm, "
                      f"{np.linalg.norm(obj_pos - grasp['obj_pos']) * 1000:4.0f} mm from grasp "
                      f"(limit {args.max_grasp_dev_mm:g}), turned {orient_off:3.0f} deg"
                      + ("" if args.no_cube_symmetry else " (any face)")) if tracking else
                     ("block NOT TRACKED: 's' found no usable mask - click the block (left) or press 'a'"
                      if time.time() - snap[P.REG_FAIL_T] < 4 else
                      f"block NOT TRACKED: mask ready ({snap[P.MASK_PX]:.0f} px) - press 's' to track"
                      if snap[P.MASK_PX] > 0 else
                      "block NOT TRACKED: click the block (left; right = background) or press 'a', then 's'"),
                     f"goals {ctl.successes}  to go {left:5.1f} deg  | {fit_txt}"
                     + (f" | {skip_n} poses skipped" if skip_n else "")
                     + (f" | target {np.degrees(rotation_angle(ctl.final, obj_quat)):.0f} deg away, "
                        f"{ctl.plan_n} step(s)" if ctl.final is not None and phase == "RUN" else "")
                     + (f"  | axis {np.round(goal_axis, 2)} (yellow, CCW seen from its tip), {args.goal_step_deg:g} deg "
                        f"steps, turned {turned:+.0f} deg  r: reverse" if goal_axis is not None else ""),
                     f"click/a: mask  s: track  m: new mask  i: re-register  z: zero gap ({gap_off * 1000:+.0f} mm)",
                     "0: home (open flat)  h: pregrasp  c: close  p: run  space: hold  q: quit"]
            if phase != "RUN" and tracking:
                # where to move the block, in hand terms (palm frame: +x palm normal, +y thumb, +z fingertips)
                dx, dy, dz = (grasp["obj_pos"] - obj_pos) * 1000
                lines.append(f"move block: {'up' if dx > 0 else 'down'} {abs(dx):3.0f} mm, "
                             f"{'to fingertips' if dz > 0 else 'to wrist'} {abs(dz):3.0f} mm, "
                             f"{'to thumb' if dy > 0 else 'to little finger'} {abs(dy):3.0f} mm")
            if note and phase != "RUN":
                lines.append(note)
            for i, txt in enumerate(lines):
                cv2.putText(vis, txt, (8, 18 + 18 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3)
                cv2.putText(vis, txt, (8, 18 + 18 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
            if not args.no_display:
                cv2.imshow(WIN, vis)
                if picker is not None:
                    status = ("reached, holding - turn the cube and SEND the next target" if reason == TARGET_REACHED else
                              f"going: {ctl.plan_n} step(s) left" if phase == "RUN" and ctl.final is not None else
                              "target set - p starts the run" if sent is not None else "not sent yet")
                    cv2.imshow(TWIN, picker.render(sym, status))
            if not proc.is_alive():
                print("[run] perception process died")
                break

            t_next += dt
            sleep = t_next - time.perf_counter()
            if sleep > 0:
                time.sleep(sleep)
            else:
                t_next = time.perf_counter()
    finally:
        hand.close()
        cmd_q.put(("quit",))
        proc.join(timeout=5)
        if proc.is_alive():
            proc.terminate()
        cv2.destroyAllWindows()
        shm.close()
        shm.unlink()
        if log["t"]:
            out = Path(args.log or ROOT / f"data/logs/inhand_{time.strftime('%Y%m%d_%H%M%S')}.npz")
            out.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(out, **{k: np.asarray(v) for k, v in log.items()},
                                joint_names=np.array(joint_names), grasp_row=row, bundle=str(args.bundle),
                                palm_gap_offset_m=gap_off)
            print(f"[run] log -> {out}")
            if vis is not None:
                cv2.imwrite(str(out.with_suffix(".png")), vis)


if __name__ == "__main__":
    main()
