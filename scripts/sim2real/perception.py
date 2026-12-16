"""Object pose in the palm frame, in its own process: RealSense -> FoundationPose++ -> T_palm_obj.

Runs as a child process of run_inhand_rotation.py (conda env foundationpose), so tracking at
~10-20 Hz never stalls the 30 Hz hand loop. It publishes into shared memory:

  * the newest T_palm_obj = inv(T_cam_palm) @ T_cam_obj, with the capture time of its frame;
  * a preview image (mask, tracked box, expected grasp outline);
  * the palm pose from the live stand tag. The stand may be moved between runs, so T_cam_palm is
    not taken from the calibration file: the tag is measured at ~5 Hz and
    T_cam_palm = T_cam_tag @ inv(T_palm_tag) is averaged over the last 3 s; T_cam_tag takes the tag's
    plane normal from the depth image (calib_tag.refine_tag_with_depth: PnP alone tilted it ~6 deg,
    ~15 mm sideways at the block), and T_palm_tag is the stand CAD's (checked by fitting the hand model) (median translation,
    mean rotation). A jump of more than PALM_JUMP_MM is accepted after 3 consistent measurements
    (the stand was moved), so one bad detection cannot move the palm. An occluded tag keeps the last
    estimate. While locked (a policy run) the estimate is frozen and the tag only checks it
    (TAG_DEV = median of the last 3 deviations). Only T_palm_tag (the tag on the stand) and the
    camera intrinsics come from the calibration.

Commands arrive on a queue: ("click", x, y, positive), ("clear",), ("auto",) (SAM box prompt
around the expected object pose), ("start",) (register on the current mask), ("reregister",),
("remask",), ("expected", T_palm_obj or None), ("palm_lock", bool), ("quit",).
"""

from __future__ import annotations

import collections
import sys
import time
import traceback
from pathlib import Path
from types import SimpleNamespace

import numpy as np

SCRIPTS = Path(__file__).resolve().parents[1]

# layout of the shared state array (float64)
(SEQ, T_FRAME, STATUS, FPS, TAG_DEV_MM, TAG_DEV_DEG, TAG_T, LOST, PREVIEW_SEQ, N_TRACKED,
 PALM_LIVE, PALM_N, PALM_SHIFT_MM, MASK_PX, REG_FAIL_T) = range(15)
PALM_JUMP_MM = 10.0           # palm moved by more than this: the stand was moved (after 3 agreeing tags)
TAG_PERIOD_S = 0.2            # tag measurement period (1 s while locked)
POSE = 16                     # 16 values: T_palm_obj, row major
CAM_PALM = 32                 # 16 values: current T_cam_palm (live tag), row major
KMAT = 48                     # 9 values: colour intrinsics
DEPTH_MATCH = 57              # depth check of the newest pose (depth_fit): fraction of samples confirmed,
DEPTH_THRU = 58               # fraction seen through (the block is not there),
DEPTH_N = 59                  # samples with valid depth (0: no check possible)
STATE_SIZE = 64
STATUS_NAMES = {0: "starting", 1: "mask", 2: "tracking", 3: "lost", -1: "error"}


def cube_corners(half):
    return np.array([[sx, sy, sz] for sx in (-half, half) for sy in (-half, half) for sz in (-half, half)])


CUBE_EDGES = [(i, j) for i in range(8) for j in range(i + 1, 8) if bin(i ^ j).count("1") == 1]
CUBE_FACES = [(k, s, [i for i in range(8) if ((i >> (2 - k)) & 1) == (s > 0)]) for k in range(3) for s in (-1, 1)]


def draw_cube(cv2, vis, K, T_cam_obj, half, color=(255, 0, 255)):
    """Wireframe cube with its camera-facing faces shaded (darker = facing the camera more), so the
    orientation reads at a glance; edges in front of the centre are thick, those behind thin."""
    P = (T_cam_obj[:3, :3] @ cube_corners(half).T).T + T_cam_obj[:3, 3]
    uv = (K @ P.T).T
    uv = uv[:, :2] / uv[:, 2:]
    view = -T_cam_obj[:3, 3] / np.linalg.norm(T_cam_obj[:3, 3])        # object -> camera
    facing = []
    for k, s, idx in CUBE_FACES:
        f = float(s * T_cam_obj[:3, k] @ view)
        if f > 0.05:
            quad = uv[idx][[0, 1, 3, 2]].astype(np.int32)                  # corner order around the face
            facing.append((f, quad))
    for rank, (f, quad) in enumerate(sorted(facing, key=lambda x: -x[0])):
        over = vis.copy()
        cv2.fillConvexPoly(over, quad, color, cv2.LINE_AA)
        cv2.addWeighted(over, (0.45, 0.25, 0.12)[min(rank, 2)], vis, 1 - (0.45, 0.25, 0.12)[min(rank, 2)], 0, vis)
    zc = T_cam_obj[2, 3]
    for i, j in CUBE_EDGES:
        front = (P[i, 2] + P[j, 2]) / 2 < zc
        cv2.line(vis, tuple(np.int32(uv[i])), tuple(np.int32(uv[j])), color, 2 if front else 1, cv2.LINE_AA)
    return vis


def mean_pose(Ts):
    """Median translation and chordal-mean rotation of 4x4 poses."""
    out = np.eye(4)
    out[:3, 3] = np.median([T[:3, 3] for T in Ts], axis=0)
    U, _, Vt = np.linalg.svd(sum(T[:3, :3] for T in Ts))
    out[:3, :3] = U @ np.diag([1.0, 1.0, np.linalg.det(U @ Vt)]) @ Vt
    return out


def pose_dev(A, B):
    """Translation (mm) and rotation (deg) between two poses."""
    R = A[:3, :3].T @ B[:3, :3]
    return (float(np.linalg.norm(A[:3, 3] - B[:3, 3]) * 1000),
            float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))))


class PalmFromTag:
    """T_cam_palm from live tag measurements (see the module docstring)."""

    def __init__(self, T_cam_palm_calib, window=15):
        self.T = np.asarray(T_cam_palm_calib, np.float64).copy()
        self.T_calib = self.T.copy()
        self.meas = collections.deque(maxlen=window)
        self.pending = []
        self.locked = False
        self.lock_devs = collections.deque(maxlen=3)
        self.live = False

    def update(self, meas):
        """One measurement; returns (dev_mm, dev_deg) to publish."""
        if self.locked:
            self.lock_devs.append(pose_dev(meas, self.T))
            return tuple(np.median(np.array(self.lock_devs), axis=0))
        if self.meas and pose_dev(meas, self.T)[0] > PALM_JUMP_MM:
            self.pending.append(meas)
            last3 = self.pending[-3:]
            if len(last3) == 3 and all(pose_dev(p, last3[-1])[0] < PALM_JUMP_MM for p in last3):
                self.meas.clear()
                self.meas.extend(last3)
                self.pending = []
            else:
                return pose_dev(meas, self.T)
        else:
            self.pending = []
            self.meas.append(meas)
        self.T = mean_pose(self.meas)
        self.live = True
        return pose_dev(meas, self.T)

    def lock(self, on):
        self.locked = bool(on)
        self.lock_devs.clear()


def depth_fit(depth, K, T_cam_obj, half, n_side=6, margin=0.7, tol_m=0.008, min_cos=0.3):
    """Check a tracked cube pose against the depth image of the same frame.

    Points on the inner part of the cube faces that face the camera are projected into the depth
    image and their predicted depth is compared with the measured one:
      * within tol_m: the block is there (match);
      * measured further by more than tol_m: the camera sees what lies behind the block, so the block
        is not there (see-through) - impossible for a correct pose;
      * measured nearer: something in front (a finger), no evidence either way.
    A pose stuck behind the real block or inside the hand gives no matches; one floating in front of
    the palm or the table gives see-through. Returns (match fraction, see-through fraction, samples
    with valid depth); fractions are of the valid samples, NaN without any."""
    g = np.linspace(-margin, margin, n_side) * half
    uu, vv = (a.ravel() for a in np.meshgrid(g, g))
    R, t = T_cam_obj[:3, :3], T_cam_obj[:3, 3]
    pts = []
    for k in range(3):
        for s in (-1.0, 1.0):
            c = t + s * half * R[:, k]                       # face centre, camera frame
            if (s * R[:, k]) @ (c / np.linalg.norm(c)) > -min_cos:
                continue                                     # facing away, or seen at a grazing angle
            a, b = R[:, (k + 1) % 3], R[:, (k + 2) % 3]
            pts.append(c + uu[:, None] * a + vv[:, None] * b)
    if not pts:
        return float("nan"), float("nan"), 0
    P = np.concatenate(pts)
    if (P[:, 2] < 0.05).any():
        return float("nan"), float("nan"), 0
    uv = (np.asarray(K, np.float64) @ P.T).T
    x, y = np.round(uv[:, 0] / uv[:, 2]).astype(int), np.round(uv[:, 1] / uv[:, 2]).astype(int)
    H, W = depth.shape[:2]
    inside = (x >= 0) & (x < W) & (y >= 0) & (y < H)
    d = np.zeros(len(P))
    d[inside] = depth[y[inside], x[inside]]
    valid = inside & np.isfinite(d) & (d > 0.05)
    n = int(valid.sum())
    if n == 0:
        return float("nan"), float("nan"), 0
    diff = d[valid] - P[valid, 2]
    return float(np.mean(np.abs(diff) <= tol_m)), float(np.mean(diff > tol_m)), n


def along_normal(T_cam_palm, off):
    """The palm frame moved by off along its own +x (the palm normal): positions in it read off lower."""
    T = np.array(T_cam_palm, np.float64)
    T[:3, 3] += off * T[:3, 0]
    return T


def worker(cfg: dict, shm_name: str, state, cmd_q) -> None:
    from multiprocessing import shared_memory

    import cv2

    sys.path.insert(0, str(SCRIPTS))
    sys.path.insert(0, str(SCRIPTS / "sim2real"))
    import fpp_realsense_track as fpp
    from calib_tag import find_tag, refine_tag_with_depth, solve_tag, tag_detector

    shm = shared_memory.SharedMemory(name=shm_name)
    H, W = cfg["height"], cfg["width"]
    preview = np.ndarray((H, W, 3), np.uint8, buffer=shm.buf)

    def publish(kv):
        with state.get_lock():
            for k, v in kv.items():
                state[k] = v

    src = None
    try:
        fpp.add_fpp_paths()
        import logging

        import torch
        logging.disable(logging.INFO)
        from obj_pose_track import adjust_pose_to_image_point

        palm = PalmFromTag(cfg["T_cam_palm"])       # calibration only until the tag is seen
        # end-to-end correction along the palm normal, measured with the block lying on the open palm
        gap_off = float(cfg.get("palm_gap_offset_m", 0.0))
        T_cam_palm = along_normal(palm.T, gap_off)
        T_palm_cam = np.linalg.inv(T_cam_palm)
        T_palm_tag = np.asarray(cfg["T_palm_tag"], np.float64)
        T_tag_palm = np.linalg.inv(T_palm_tag)
        src = fpp.RealSenseSource(cfg.get("serial"), W, H, 30, cfg.get("zfar", 1.5))
        K = src.K
        publish({KMAT + i: float(v) for i, v in enumerate(np.asarray(K, np.float64).reshape(-1))})
        publish({CAM_PALM + i: float(v) for i, v in enumerate(T_cam_palm.reshape(-1))})
        print(f"[perception] {src.name}", flush=True)
        est, to_origin, bbox3d, obj_size = fpp.load_estimator(
            SimpleNamespace(mesh=cfg["mesh"], mesh_scale=1.0, mesh_color=None))
        cutie = fpp.CutieTracker()
        sam = fpp.Sam2Clicker(cfg.get("sam2", "large"))
        viz = {"K": K, "to_origin": to_origin, "bbox": bbox3d, "axis": max(obj_size, 0.03)}
        half = cfg["object_half_size_m"]
        det = tag_detector()
        # FoundationPose's Utils reloads `logging` on import (set_logging_format), which undoes the
        # disable above; silence its per-frame INFO lines again now that it is loaded.
        logging.disable(logging.INFO)
        print("[perception] models ready", flush=True)

        def sam_mask(rgb, pos, neg, box=None):
            if not pos and box is None:
                return None
            kw = {}
            if pos or neg:
                kw["point_coords"] = np.array(pos + neg, np.float32)
                kw["point_labels"] = np.array([1] * len(pos) + [0] * len(neg), np.int32)
            if box is not None:
                kw["box"] = np.asarray(box, np.float32)[None]
            with fpp.cpu_default_tensors(), torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                sam.pred.set_image(rgb)
                masks, scores, _ = sam.pred.predict(multimask_output=box is None and len(pos) == 1, **kw)
            return np.asarray(masks[int(np.argmax(scores))]) > 0

        def project(T_cam_x, pts):
            pc = (T_cam_x[:3, :3] @ pts.T).T + T_cam_x[:3, 3]
            uv = (K @ pc.T).T
            return uv[:, :2] / uv[:, 2:]

        mode = "mask"
        pos, neg, mask, expected = [], [], None, None
        pose_cam = None
        cur_mask = None
        lost = 0
        n_tracked = 0
        last_seq = None
        fps = 0.0
        t_prev = time.time()
        t_tag = 0.0
        publish({STATUS: 1})
        while True:
            # ---- commands
            while not cmd_q.empty():
                c = cmd_q.get_nowait()
                if c[0] == "quit":
                    return
                if c[0] == "click":
                    (pos if c[3] else neg).append([float(c[1]), float(c[2])])
                    mode, mask = "mask", "dirty"
                elif c[0] == "clear":
                    pos, neg, mask, mode = [], [], None, "mask"
                elif c[0] == "remask":
                    pos, neg, mask, mode = [], [], None, "mask"
                    publish({STATUS: 1})
                elif c[0] == "expected":
                    expected = None if c[1] is None else np.asarray(c[1], np.float64)
                elif c[0] == "auto":
                    mask = "auto"
                    mode = "mask"
                elif c[0] == "start":
                    mode = "register"
                elif c[0] == "reregister" and mode == "track":
                    mode = "reregister"
                elif c[0] == "palm_lock":
                    palm.lock(c[1])
                elif c[0] == "palm_offset":
                    gap_off = float(c[1])
                    T_cam_palm = along_normal(palm.T, gap_off)
                    T_palm_cam = np.linalg.inv(T_cam_palm)
                    publish({CAM_PALM + i: float(v) for i, v in enumerate(T_cam_palm.reshape(-1))})

            item = src.read(last_seq, timeout=2.0)
            if item is None:
                continue
            last_seq, bgr, depth, t_frame = item
            rgb = bgr[..., ::-1].copy()

            # ---- mask from clicks / expected pose
            if isinstance(mask, str) and mask == "dirty":
                mask = sam_mask(rgb, pos, neg)
            elif isinstance(mask, str) and mask == "auto":
                T = expected if expected is not None else None
                if T is None:
                    print("[perception] auto mask needs an expected pose", flush=True)
                    mask = None
                else:
                    uv = project(T_cam_palm @ T, cube_corners(half))
                    lo, hi = uv.min(0), uv.max(0)
                    pad = 0.15 * (hi - lo)
                    box = np.concatenate([lo - pad, hi + pad])
                    mask = sam_mask(rgb, [list(uv.mean(0))], [], box)

            # ---- register / track
            if mode in ("register", "reregister"):
                m = cur_mask if mode == "reregister" else (mask if isinstance(mask, np.ndarray) else None)
                if m is None or not m.any() or ((depth > 0.001) & m).sum() < 50:
                    print("[perception] no usable mask: click the object or press 'a' first", flush=True)
                    publish({REG_FAIL_T: time.time()})
                    mode = "mask" if mode == "register" else "track"
                else:
                    pose_cam = est.register(K=K, rgb=rgb, depth=depth, ob_mask=m, iteration=10)
                    cur_mask, _ = cutie.init(rgb, m)
                    mode, lost, n_tracked = "track", 0, 0
                    print(f"[perception] registered; object at {np.round(pose_cam[:3, 3] * 100, 1)} cm (camera)",
                          flush=True)
            elif mode == "track":
                cur_mask, bb = cutie.track(rgb)
                if bb is not None:
                    est.pose_last = adjust_pose_to_image_point(ob_in_cam=est.pose_last, K=K,
                                                               x=bb[0] + bb[2] / 2, y=bb[1] + bb[3] / 2)
                    lost = 0
                else:
                    lost += 1
                pose_cam = est.track_one(rgb=rgb, depth=depth, K=K, iteration=cfg.get("track_iter", 3))
                n_tracked += 1
                fit_match, fit_thru, fit_n = depth_fit(depth, K, pose_cam, half)   # same frame as the pose
                T_palm_obj = T_palm_cam @ pose_cam
                now = time.time()
                fps = 0.9 * fps + 0.1 / max(now - t_prev, 1e-3) if fps else 1.0 / max(now - t_prev, 1e-3)
                t_prev = now
                with state.get_lock():
                    state[SEQ] += 1
                    state[T_FRAME] = t_frame
                    state[STATUS] = 2 if lost < 5 else 3
                    state[FPS] = fps
                    state[LOST] = lost
                    state[N_TRACKED] = n_tracked
                    state[POSE:POSE + 16] = T_palm_obj.reshape(-1).tolist()
                    state[DEPTH_MATCH], state[DEPTH_THRU], state[DEPTH_N] = fit_match, fit_thru, fit_n

            # ---- palm pose from the live stand tag (frozen and only checked while locked)
            if time.time() - t_tag > (1.0 if palm.locked else TAG_PERIOD_S):
                t_tag = time.time()
                c, _ = find_tag(det, bgr, cfg["tag_id"])
                if c is not None:
                    T_ct, _ = solve_tag(c, K, cfg["tag_size_m"])
                    T_ct, _, _ = refine_tag_with_depth(T_ct, c, depth, K)   # tilt from depth (PnP: ~6 deg off)
                    dmm, ddeg = palm.update(T_ct @ T_tag_palm)
                    T_cam_palm = along_normal(palm.T, gap_off)
                    T_palm_cam = np.linalg.inv(T_cam_palm)
                    publish({TAG_DEV_MM: dmm, TAG_DEV_DEG: ddeg, TAG_T: t_tag, PALM_LIVE: float(palm.live),
                             PALM_N: len(palm.meas), PALM_SHIFT_MM: pose_dev(palm.T, palm.T_calib)[0],
                             **{CAM_PALM + i: float(v) for i, v in enumerate(T_cam_palm.reshape(-1))}})
                # tag not seen (e.g. behind the block): keep the last estimate; TAG_T tells its age

            # ---- preview
            show_mask = cur_mask if mode == "track" else (mask if isinstance(mask, np.ndarray) else None)
            vis = fpp.draw_overlay(bgr, show_mask, pose_cam if mode == "track" else None, viz,
                                   points=[(p, True) for p in pos] + [(p, False) for p in neg])
            if expected is not None:
                draw_cube(cv2, vis, K, T_cam_palm @ expected, half)
            preview[:] = vis
            with state.get_lock():
                state[PREVIEW_SEQ] += 1
                state[MASK_PX] = float(show_mask.sum()) if show_mask is not None else 0.0
    except Exception:
        traceback.print_exc()
        publish({STATUS: -1})
    finally:
        if src is not None:
            src.close()
        shm.close()
