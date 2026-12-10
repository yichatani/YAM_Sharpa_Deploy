#!/usr/bin/env python
"""
Live 6-DoF pose tracking of a known object (mesh) with FoundationPose++ on an Intel RealSense.

  1. MASK   live view: LEFT click = point on the object, RIGHT click = background point.
            SAM2 shows the mask.            's' start | 'r' clear points | 'q' quit
  2. INIT   FoundationPose registration on that frame (~3 s, once) + Cutie (2D tracker) init.
  3. TRACK  per frame: Cutie mask/box -> re-centre the last pose on it [-> Kalman filter]
            -> FoundationPose refinement.
            'i' re-register with the current Cutie mask | 'm' back to MASK | 'q' quit

Run (conda activate foundationpose; from anywhere):
  python scripts/fpp_realsense_track.py --mesh model.obj --mesh-scale 0.01     # model in cm

Options worth knowing:
  --kalman                 smooth rotation with FP++'s Kalman filter
  --save-poses out.npz     poses (T_cam_obj, in the mesh frame), timestamps, K
  --save-video out.mp4     the visualisation
  --record DIR             save the tracked RGB-D as an FP++ testcase
                           (color/, depth/, cam_K.txt, 0_mask.png) for src/obj_pose_track.py
  --replay-dir DIR         run on a recorded testcase instead of the camera (DIR/cam_K.txt or --cam-k)
  --init-mask PNG          skip the click step: mask of the first frame
  --points "x,y;x,y"       click points from the command line (auto start); add --no-display to
                           run headless
"""

import argparse
import json
import os
import sys
import threading
import time
import warnings
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]  # YAM_Sharpa_Deploy
FPP = ROOT / "FoundationPose-plus-plus"
SAM2_CKPT_DIR = ROOT / "point-to-pose" / "checkpoints" / "sam2.1"
SAM2_MODELS = {  # name -> (hydra config inside the sam2 package, checkpoint file)
    "large": ("configs/sam2.1/sam2.1_hiera_l.yaml", "sam2.1_hiera_large.pt"),
    "small": ("configs/sam2.1/sam2.1_hiera_s.yaml", "sam2.1_hiera_small.pt"),
}
WIN = "FoundationPose++ (RealSense)"
warnings.filterwarnings("ignore", message=".*set_default_tensor_type.*")


# =============================================================================== helpers
class cpu_default_tensors:
    """FoundationPose's refiner switches torch's *global* default tensor type to CUDA (see
    learning/training/predict_pose_refine.py). Model construction (torch.load of legacy
    checkpoints) and SAM2 must run with the normal CPU default, or they fail."""

    def __enter__(self):
        import torch
        self.was_cuda = torch.empty(0).is_cuda
        if self.was_cuda:
            torch.set_default_tensor_type(torch.FloatTensor)

    def __exit__(self, *exc):
        import torch
        if self.was_cuda:
            torch.set_default_tensor_type(torch.cuda.FloatTensor)


def add_fpp_paths():
    """FoundationPose++, FoundationPose and Cutie are used from the repo clone, not installed."""
    for p in (FPP / "src", FPP, FPP / "FoundationPose", FPP / "Cutie"):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))


def fresh_hydra():
    """SAM2 and Cutie each initialise Hydra's global state with their own config dir."""
    from hydra.core.global_hydra import GlobalHydra
    GlobalHydra.instance().clear()


def parse_points(spec):
    if not spec:
        return []
    return [[float(v) for v in p.split(",")] for p in spec.split(";") if p.strip()]


def parse_K(spec, folder=None):
    if spec:
        if os.path.isfile(spec):
            return np.loadtxt(spec).reshape(3, 3)
        return np.array(json.loads(spec), dtype=np.float64).reshape(3, 3)
    if folder and (Path(folder) / "cam_K.txt").is_file():
        return np.loadtxt(Path(folder) / "cam_K.txt").reshape(3, 3)
    raise SystemExit("--replay-dir needs camera intrinsics: DIR/cam_K.txt or --cam-k")


def sorted_frames(folder):
    files = [f for f in os.listdir(folder) if f.endswith((".png", ".jpg"))]
    return sorted(files, key=lambda f: float("".join(c for c in Path(f).stem if c.isdigit() or c == ".") or 0))


# =============================================================================== sources
class RealSenseSource:
    """Aligned color+depth from a RealSense. A background thread keeps only the newest frame,
    so slow processing never builds up latency."""
    live = True

    def __init__(self, serial, width, height, fps, zfar):
        import pyrealsense2 as rs
        self.pipe = rs.pipeline()
        cfg = rs.config()
        if serial:
            cfg.enable_device(str(serial))
        cfg.enable_stream(rs.stream.depth, width, height, rs.format.z16, fps)
        cfg.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
        prof = self.pipe.start(cfg)
        dev = prof.get_device()
        self.depth_scale = dev.first_depth_sensor().get_depth_scale()
        intr = prof.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
        self.K = np.array([[intr.fx, 0, intr.ppx], [0, intr.fy, intr.ppy], [0, 0, 1]], dtype=np.float64)
        self.fps = fps
        self.name = f"{dev.get_info(rs.camera_info.name)} #{dev.get_info(rs.camera_info.serial_number)} {width}x{height}@{fps}"
        self.align = rs.align(rs.stream.color)
        self.zfar = zfar
        self._lock = threading.Lock()
        self._latest = None
        self._seq = 0
        self._stop = False
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        while not self._stop:
            try:
                frames = self.align.process(self.pipe.wait_for_frames(2000))
            except RuntimeError:
                continue
            c, d = frames.get_color_frame(), frames.get_depth_frame()
            if not c or not d:
                continue
            bgr = np.asanyarray(c.get_data()).copy()
            depth = np.asanyarray(d.get_data()).astype(np.float32) * self.depth_scale
            depth[(depth < 0.001) | (depth > self.zfar)] = 0
            with self._lock:
                self._seq += 1
                self._latest = (self._seq, bgr, depth, time.time())

    def read(self, last_seq=None, timeout=3.0):
        """Newest frame that is newer than last_seq: (seq, bgr, depth_m, t), or None on timeout."""
        t0 = time.time()
        while time.time() - t0 < timeout:
            with self._lock:
                item = self._latest
            if item is not None and item[0] != last_seq:
                return item
            time.sleep(0.001)
        return None

    def close(self):
        self._stop = True
        self._thread.join(timeout=1.0)
        self.pipe.stop()


class ReplaySource:
    """A recorded FP++ testcase: DIR/color/*.png, DIR/depth/*.png (uint16, mm)."""
    live = False

    def __init__(self, folder, K, zfar, fps=30):
        self.folder = Path(folder)
        self.colors = sorted_frames(self.folder / "color")
        self.depths = sorted_frames(self.folder / "depth")
        assert self.colors and len(self.colors) == len(self.depths), "color/ and depth/ must match"
        self.K, self.zfar, self.fps = K, zfar, fps
        self.name = f"replay {self.folder} ({len(self.colors)} frames)"
        self.i = 0

    def read(self, last_seq=None, timeout=None):
        if self.i >= len(self.colors):
            return None
        bgr = cv2.imread(str(self.folder / "color" / self.colors[self.i]))
        depth = cv2.imread(str(self.folder / "depth" / self.depths[self.i]), -1).astype(np.float32) / 1000.0
        depth[(depth < 0.001) | (depth > self.zfar)] = 0
        self.i += 1
        return (self.i, bgr, depth, time.time())

    def close(self):
        pass


class Recorder:
    """Writes frames in FP++'s testcase layout, so src/obj_pose_track.py can re-run it offline."""

    def __init__(self, folder, K):
        self.folder = Path(folder)
        (self.folder / "color").mkdir(parents=True, exist_ok=True)
        (self.folder / "depth").mkdir(parents=True, exist_ok=True)
        np.savetxt(self.folder / "cam_K.txt", K)
        self.n = 0

    def write(self, bgr, depth, mask=None):
        cv2.imwrite(str(self.folder / "color" / f"{self.n}.png"), bgr)
        cv2.imwrite(str(self.folder / "depth" / f"{self.n}.png"), np.round(depth * 1000).astype(np.uint16))
        if mask is not None and self.n == 0:
            cv2.imwrite(str(self.folder / "0_mask.png"), mask.astype(np.uint8) * 255)
        self.n += 1


# =============================================================================== models
class Sam2Clicker:
    def __init__(self, model):
        cfg, ckpt = SAM2_MODELS[model]
        ckpt = SAM2_CKPT_DIR / ckpt
        if not ckpt.is_file():
            raise SystemExit(f"SAM2 checkpoint not found: {ckpt}")
        with cpu_default_tensors():
            fresh_hydra()
            from hydra import initialize_config_module
            initialize_config_module("sam2", version_base="1.2")
            from sam2.build_sam import build_sam2
            from sam2.sam2_image_predictor import SAM2ImagePredictor
            self.pred = SAM2ImagePredictor(build_sam2(cfg, str(ckpt), device="cuda"))
            fresh_hydra()

    def __call__(self, rgb, pos, neg):
        import torch
        if not pos:
            return None
        pts = np.array(pos + neg, dtype=np.float32)
        lbl = np.array([1] * len(pos) + [0] * len(neg), dtype=np.int32)
        with cpu_default_tensors(), torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            self.pred.set_image(rgb)
            masks, scores, _ = self.pred.predict(point_coords=pts, point_labels=lbl,
                                                 multimask_output=len(pts) == 1)
        return np.asarray(masks[int(np.argmax(scores))]) > 0


class CutieTracker:
    """Cutie video-object segmentation as the 2D tracker; like FP++'s VOT.Cutie but it also
    returns the mask (for display and re-registration)."""

    def __init__(self, seg_threshold=0.1, erosion=5):
        with cpu_default_tensors():
            fresh_hydra()
            from cutie.utils.get_default_model import get_default_model
            self.model = get_default_model()
            fresh_hydra()
        self.seg_threshold, self.erosion = seg_threshold, erosion
        self.proc = None

    def _step(self, rgb, mask=None):
        import torch
        from torchvision.transforms.functional import to_tensor
        with torch.no_grad():
            img = to_tensor(rgb).cuda().float()
            if mask is None:
                prob = self.proc.step(img)
            else:
                prob = self.proc.step(img, torch.from_numpy(mask.astype(np.uint8)).cuda(), objects=[1])
            m = self.proc.output_prob_to_mask(prob, segment_threshold=self.seg_threshold).cpu().numpy() > 0
        return m, self._bbox(m)

    def init(self, rgb, mask):
        from cutie.inference.inference_core import InferenceCore
        self.proc = InferenceCore(self.model, cfg=self.model.cfg)
        self.proc.max_internal_size = -1
        return self._step(rgb, mask)

    def track(self, rgb):
        return self._step(rgb)

    def _bbox(self, m):
        m = cv2.erode(m.astype(np.uint8), np.ones((self.erosion, self.erosion), np.uint8))
        ys, xs = np.nonzero(m)
        if len(xs) == 0:
            return None
        return [xs.min(), ys.min(), xs.max() - xs.min(), ys.max() - ys.min()]


def load_estimator(args):
    import trimesh
    with cpu_default_tensors():
        from FoundationPose.estimater import FoundationPose, PoseRefinePredictor, ScorePredictor, dr
        from Utils import trimesh_add_pure_colored_texture
        mesh = trimesh.load(args.mesh)
        if isinstance(mesh, trimesh.Scene):
            mesh = mesh.dump(concatenate=True)
        mesh.apply_scale(args.mesh_scale)
        if args.mesh_color:
            mesh = trimesh_add_pure_colored_texture(mesh, color=np.array(args.mesh_color), resolution=10)
        ext = mesh.extents
        print(f"[mesh] {args.mesh}: extents {ext[0]*100:.1f} x {ext[1]*100:.1f} x {ext[2]*100:.1f} cm "
              f"after --mesh-scale {args.mesh_scale}, textured={getattr(mesh.visual, 'kind', None)}")
        if ext.max() > 1.0 or ext.max() < 0.01:
            print("[mesh] !! that size looks wrong for a hand-held object -- check --mesh-scale (meters)")
        est = FoundationPose(model_pts=mesh.vertices, model_normals=mesh.vertex_normals, mesh=mesh,
                             scorer=ScorePredictor(), refiner=PoseRefinePredictor(),
                             glctx=dr.RasterizeCudaContext())
    to_origin, extents = trimesh.bounds.oriented_bounds(mesh)
    return est, to_origin, np.stack([-extents / 2, extents / 2], axis=0).reshape(2, 3), float(extents.max())


# =============================================================================== drawing
def draw_overlay(bgr, mask=None, pose=None, viz=None, lines=(), points=None):
    vis = bgr.copy()
    if mask is not None and mask.any():
        vis[mask] = (0.55 * vis[mask] + 0.45 * np.array([0, 140, 255])).astype(np.uint8)
    if pose is not None and viz is not None:
        from Utils import draw_posed_3d_box, draw_xyz_axis
        center = pose @ np.linalg.inv(viz["to_origin"])
        vis = draw_posed_3d_box(viz["K"], img=vis, ob_in_cam=center, bbox=viz["bbox"])
        vis = draw_xyz_axis(vis, ob_in_cam=center, scale=viz["axis"], K=viz["K"], thickness=2,
                            transparency=0, is_input_rgb=False)
    if points:
        for (x, y), positive in points:
            cv2.circle(vis, (int(x), int(y)), 5, (0, 255, 0) if positive else (0, 0, 255), -1)
            cv2.circle(vis, (int(x), int(y)), 5, (255, 255, 255), 1)
    for i, (txt, col) in enumerate(lines):
        cv2.putText(vis, txt, (8, 20 + 20 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3)
        cv2.putText(vis, txt, (8, 20 + 20 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 1)
    return vis


# =============================================================================== main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mesh", required=True, help="object model (.obj/.ply/.stl/...)")
    ap.add_argument("--mesh-scale", type=float, default=1.0, help="model units -> meters (cm: 0.01, mm: 0.001)")
    ap.add_argument("--mesh-color", type=lambda s: [int(v) for v in s.split(",")], default=None,
                    help="'R,G,B': paint an untextured model one color (FP++'s --apply_color)")
    # source
    ap.add_argument("--serial", default=None, help="RealSense serial (default: first camera)")
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--zfar", type=float, default=2.0, help="ignore depth beyond this (m)")
    ap.add_argument("--replay-dir", default=None, help="recorded testcase (color/, depth/) instead of the camera")
    ap.add_argument("--cam-k", default=None, help="intrinsics for --replay-dir: JSON 3x3 or a txt file")
    # mask
    ap.add_argument("--sam2", default="large", choices=list(SAM2_MODELS), help="SAM2 model for the click mask")
    ap.add_argument("--init-mask", default=None, help="mask PNG of the first frame (skips clicking)")
    ap.add_argument("--points", default="", help="'x,y;x,y' object points (auto start)")
    ap.add_argument("--neg-points", default="", help="'x,y;x,y' background points")
    ap.add_argument("--warmup", type=int, default=None,
                    help="frames to wait before an automatic start (default 30 live, 0 replay)")
    # tracking
    ap.add_argument("--est-refine-iter", type=int, default=10, help="refiner iterations at registration (FP++ default 10)")
    ap.add_argument("--track-refine-iter", type=int, default=3,
                    help="refiner iterations per tracked frame (FP++ demo 3, FP++ default 5: slower, steadier)")
    ap.add_argument("--no-2d-tracker", action="store_true", help="plain FoundationPose tracking (no Cutie)")
    ap.add_argument("--kalman", action="store_true", help="FP++ Kalman filter on the 6D pose")
    ap.add_argument("--kf-noise", type=float, default=0.05, help="Kalman measurement noise scale")
    ap.add_argument("--auto-reinit", action="store_true",
                    help="re-register automatically when the object reappears after being lost")
    # output
    ap.add_argument("--save-poses", default=None, help="write poses to this .npz on exit")
    ap.add_argument("--save-video", default=None, help="write the visualisation to this .mp4")
    ap.add_argument("--record", default=None, help="save tracked frames as an FP++ testcase folder")
    ap.add_argument("--no-display", action="store_true")
    ap.add_argument("--max-frames", type=int, default=0, help="stop after this many tracked frames (0 = no limit)")
    args = ap.parse_args()

    pos, neg = parse_points(args.points), parse_points(args.neg_points)
    auto_start = bool(pos) or args.init_mask is not None
    if args.no_display and not auto_start:
        raise SystemExit("--no-display needs --points or --init-mask")
    show = not args.no_display

    # Window first (before torch/torchvision are imported), then the models.
    clicks = {"pos": [], "neg": [], "dirty": False, "enabled": True}
    if show:
        cv2.namedWindow(WIN, cv2.WINDOW_AUTOSIZE)

        def on_mouse(event, x, y, _flags, _param):
            if not clicks["enabled"]:
                return
            if event == cv2.EVENT_LBUTTONDOWN:
                clicks["pos"].append([x, y]); clicks["dirty"] = True
            elif event == cv2.EVENT_RBUTTONDOWN:
                clicks["neg"].append([x, y]); clicks["dirty"] = True
        cv2.setMouseCallback(WIN, on_mouse)

    add_fpp_paths()
    import logging
    import torch
    logging.disable(logging.INFO)  # FoundationPose logs every step at INFO
    from obj_pose_track import (adjust_pose_to_image_point, get_6d_pose_arr_from_mat,
                                get_mat_from_6d_pose_arr, get_pose_xy_from_image_point)
    from utils.kalman_filter_6d import KalmanFilter6D

    # ---- source
    if args.replay_dir:
        src = ReplaySource(args.replay_dir, parse_K(args.cam_k, args.replay_dir), args.zfar)
    else:
        src = RealSenseSource(args.serial, args.width, args.height, args.fps, args.zfar)
    K = src.K
    print(f"[source] {src.name}\n[source] K = {K.tolist()}")
    warmup = args.warmup if args.warmup is not None else (30 if src.live else 0)

    # ---- models (all built before the first registration: see cpu_default_tensors)
    t0 = time.time()
    est, to_origin, bbox3d, obj_size = load_estimator(args)
    cutie = None if args.no_2d_tracker else CutieTracker()
    sam = None if args.init_mask else Sam2Clicker(args.sam2)
    viz = {"K": K, "to_origin": to_origin, "bbox": bbox3d, "axis": max(obj_size, 0.03)}
    print(f"[models] loaded in {time.time() - t0:.1f} s")

    kf = KalmanFilter6D(args.kf_noise) if args.kalman else None
    kf_state = {}
    recorder = None
    writer = None
    log = {"poses": [], "t": [], "frame": []}
    stats = {"cutie": [], "fp": [], "dt": []}

    def register(rgb, depth, mask, bgr=None):
        """FoundationPose registration + Cutie init on one frame. Returns the pose or None."""
        valid = (depth > 0.001) & mask
        if valid.sum() < 50:
            print(f"[init] only {int(valid.sum())} mask pixels have depth -- pick the object again")
            return None
        t = time.time()
        pose = est.register(K=K, rgb=rgb, depth=depth, ob_mask=mask, iteration=args.est_refine_iter)
        if cutie is not None:
            cutie.init(rgb, mask)
        if kf is not None:
            kf_state["mean"], kf_state["cov"] = kf.initiate(get_6d_pose_arr_from_mat(pose))
        print(f"[init] registered in {time.time() - t:.2f} s, object at "
              f"{[round(float(v), 1) for v in pose[:3, 3] * 100]} cm (camera frame)")
        return pose

    def track(rgb, depth):
        mask, bb = (None, None)
        t = time.time()
        if cutie is not None:
            mask, bb = cutie.track(rgb)
        t_cut = time.time() - t
        if bb is not None:
            cx, cy = bb[0] + bb[2] / 2, bb[1] + bb[3] / 2
            if kf is None:
                est.pose_last = adjust_pose_to_image_point(ob_in_cam=est.pose_last, K=K, x=cx, y=cy)
            else:
                m, c = kf.update(kf_state["mean"], kf_state["cov"], get_6d_pose_arr_from_mat(est.pose_last))
                xy = np.array(get_pose_xy_from_image_point(ob_in_cam=est.pose_last, K=K, x=cx, y=cy))
                m, c = kf.update_from_xy(m, c, xy)
                est.pose_last = torch.from_numpy(get_mat_from_6d_pose_arr(m[:6])).unsqueeze(0).to(est.pose_last.device)
                kf_state["mean"], kf_state["cov"] = m, c
        t = time.time()
        pose = est.track_one(rgb=rgb, depth=depth, K=K, iteration=args.track_refine_iter)
        t_fp = time.time() - t
        if kf is not None and bb is not None:
            kf_state["mean"], kf_state["cov"] = kf.predict(kf_state["mean"], kf_state["cov"])
        return pose, mask, bb is not None or cutie is None, t_cut, t_fp

    state = "mask"
    last_seq = None
    frame = None
    preview = None
    pose = None
    track_mask = None
    lost_frames = 0
    n_seen = n_tracked = 0
    fps_ema = None
    t_prev = time.time()
    t_report = time.time()
    init_mask_img = None
    if args.init_mask:
        init_mask_img = cv2.imread(args.init_mask, 0) > 0
    clicks["pos"], clicks["neg"] = [list(p) for p in pos], [list(p) for p in neg]
    clicks["dirty"] = bool(pos)

    try:
        while True:
            # ------------------------------------------------------------ MASK
            if state == "mask":
                clicks["enabled"] = True
                if frame is None or src.live:
                    item = src.read(last_seq)
                    if item is None:
                        print("[source] no frame"); break
                    last_seq, bgr, depth, _ = item
                    frame = (bgr, depth, bgr[..., ::-1].copy())
                    n_seen += 1
                bgr, depth, rgb = frame
                if init_mask_img is None and sam is None:
                    print("[mask] loading SAM2 ...")
                    sam = Sam2Clicker(args.sam2)
                if init_mask_img is not None:
                    preview = init_mask_img
                elif clicks["dirty"] and clicks["pos"]:
                    preview = sam(rgb, clicks["pos"], clicks["neg"])
                    clicks["dirty"] = False
                elif not clicks["pos"]:
                    preview = None
                start = auto_start and n_seen > warmup
                key = -1
                if show:
                    pts = [(p, True) for p in clicks["pos"]] + [(p, False) for p in clicks["neg"]]
                    lines = [("MASK: left click object, right click background", (255, 255, 255)),
                             ("'s' start   'r' clear   'q' quit", (255, 255, 255))]
                    cv2.imshow(WIN, draw_overlay(bgr, preview, lines=lines, points=pts))
                    key = cv2.waitKey(1 if src.live else 30) & 0xFF
                if key == ord("q"):
                    break
                if key == ord("r"):
                    clicks["pos"], clicks["neg"], preview = [], [], None
                if key == ord("s") or start:
                    if init_mask_img is None:
                        if not clicks["pos"]:
                            print("[mask] click the object first"); continue
                        preview = sam(rgb, clicks["pos"], clicks["neg"])  # on exactly this frame
                    if preview is None or not preview.any():
                        print("[mask] empty mask"); auto_start = False; continue
                    pose = register(rgb, depth, preview)
                    if pose is None:
                        auto_start = False; init_mask_img = None; continue
                    track_mask = preview
                    if args.record and recorder is None:
                        recorder = Recorder(args.record, K)
                    if recorder is not None:
                        recorder.write(bgr, depth, preview)
                    log["poses"].append(pose); log["t"].append(time.time()); log["frame"].append(last_seq)
                    state, auto_start, init_mask_img, lost_frames = "track", False, None, 0
                    clicks["enabled"] = False
                    t_prev = time.time()
                continue

            # ------------------------------------------------------------ TRACK
            item = src.read(last_seq)
            if item is None:
                print("[source] end of stream" if not src.live else "[source] no frame"); break
            last_seq, bgr, depth, t_frame = item
            rgb = bgr[..., ::-1].copy()
            pose, track_mask, visible, t_cut, t_fp = track(rgb, depth)
            n_tracked += 1
            lost_frames = 0 if visible else lost_frames + 1
            if args.auto_reinit and visible and lost_frames == 0 and stats.get("was_lost", False):
                print("[track] object back -- re-registering"); p = register(rgb, depth, track_mask)
                pose = p if p is not None else pose
            stats["was_lost"] = lost_frames >= 5
            now = time.time()
            dt = now - t_prev; t_prev = now
            fps_ema = 1 / dt if fps_ema is None else 0.9 * fps_ema + 0.1 / dt
            stats["cutie"].append(t_cut); stats["fp"].append(t_fp); stats["dt"].append(dt)
            log["poses"].append(pose); log["t"].append(t_frame); log["frame"].append(last_seq)
            if recorder is not None:
                recorder.write(bgr, depth)

            t_cm = pose[:3, 3] * 100
            status = ("LOST (no mask)", (0, 0, 255)) if lost_frames >= 5 else ("TRACKING", (0, 255, 0))
            lines = [(f"{status[0]}   {fps_ema:4.1f} FPS  (cutie {t_cut*1e3:.0f} ms, fp {t_fp*1e3:.0f} ms)", status[1]),
                     (f"t = [{t_cm[0]:6.1f} {t_cm[1]:6.1f} {t_cm[2]:6.1f}] cm", (255, 255, 255)),
                     ("'i' re-register   'm' new mask   'q' quit", (255, 255, 255))]
            if show or writer is not None or args.save_video:
                vis = draw_overlay(bgr, track_mask, pose, viz, lines)
                if args.save_video and writer is None:
                    writer = cv2.VideoWriter(args.save_video, cv2.VideoWriter_fourcc(*"mp4v"),
                                             src.fps, (vis.shape[1], vis.shape[0]))
                if writer is not None:
                    writer.write(vis)
                if show:
                    cv2.imshow(WIN, vis)
            if now - t_report > 2.0:
                t_report = now
                print(f"[track] frame {n_tracked}: {fps_ema:.1f} FPS, t={[round(float(v), 1) for v in t_cm]} cm, "
                      f"{'LOST' if lost_frames >= 5 else 'ok'}")
            key = cv2.waitKey(1) & 0xFF if show else -1
            if key == ord("q") or (args.max_frames and n_tracked >= args.max_frames):
                break
            if key == ord("i"):
                if track_mask is not None and track_mask.any():
                    p = register(rgb, depth, track_mask)
                    pose = p if p is not None else pose
                else:
                    print("[track] no current mask -- press 'm' to pick the object again")
            if key == ord("m"):
                if sam is None:
                    print("[mask] loading SAM2 ...")
                    sam = Sam2Clicker(args.sam2)
                state, frame, preview = "mask", None, None
                clicks["pos"], clicks["neg"] = [], []
    except KeyboardInterrupt:
        pass
    finally:
        src.close()
        if writer is not None:
            writer.release()
        if show:
            cv2.destroyAllWindows()

    if stats["dt"]:
        ms = lambda v: np.median(v[1:] if len(v) > 1 else v) * 1e3  # noqa: E731
        print(f"[done] tracked {n_tracked} frames: median {1000 / ms(stats['dt']):.1f} FPS "
              f"(cutie {ms(stats['cutie']):.0f} ms, foundationpose {ms(stats['fp']):.0f} ms)")
    if args.save_poses and log["poses"]:
        np.savez(args.save_poses, poses=np.stack(log["poses"]), timestamps=np.array(log["t"]),
                 frames=np.array(log["frame"]), K=K, mesh=str(args.mesh), mesh_scale=args.mesh_scale)
        print(f"[done] poses (T_cam_obj, mesh frame) -> {args.save_poses}")
    if recorder is not None:
        print(f"[done] recorded {recorder.n} frames -> {args.record}")


if __name__ == "__main__":
    main()
