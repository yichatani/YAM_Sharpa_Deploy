#!/usr/bin/env python
"""
Record an object with a RealSense: RGB + depth video and a mask of the object in every frame.

  1. Click the object (LEFT = object, RIGHT = background); SAM2 shows the mask.
  2. 's' starts recording: the clicked mask is frame 0, Cutie carries it through the video.
     Keep the object still and unoccluded for the first second -- frame 0 is what
     build_object_mesh.py turns into a mesh by default. Then turn it around if you want
     (by hand is fine: the hand is not part of the mask).
  3. 's' again (or --frames N) stops and saves. 'r' clears the clicks, 'q' quits.

Output DIR (FoundationPose++ testcase layout, so src/obj_pose_track.py can run on it as well):
  color/000000.png  depth/000000.png (uint16, mm)  masks/000000.png  0_mask.png  cam_K.txt  meta.json

Next:  conda activate sam3d && python scripts/build_object_mesh.py DIR

Run (conda activate foundationpose):
  python scripts/capture_object.py --out data/objects/blue_block
  python scripts/capture_object.py --out DIR --points "990,480" --frames 90 --no-display   # headless

Records at 1280x720 by default (the model gets better the more pixels the object covers; tracking can
still run at 640x480, the model is in meters). The D435 needs >= ~0.3 m at 720p.
"""

import argparse
import json
import queue
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fpp_realsense_track import (CutieTracker, RealSenseSource, Sam2Clicker, SAM2_MODELS,  # noqa: E402
                                 add_fpp_paths, draw_overlay, parse_points)

WIN = "capture object"


class FrameWriter:
    """Writes PNGs on a background thread so recording keeps up with the camera."""

    def __init__(self, out):
        self.out = Path(out)
        for d in ("color", "depth", "masks"):
            (self.out / d).mkdir(parents=True, exist_ok=True)
        self.q = queue.Queue(maxsize=256)
        self.t = threading.Thread(target=self._run, daemon=True)
        self.t.start()

    def _run(self):
        while True:
            item = self.q.get()
            if item is None:
                return
            i, bgr, depth_m, mask = item
            name = f"{i:06d}.png"
            cv2.imwrite(str(self.out / "color" / name), bgr)
            cv2.imwrite(str(self.out / "depth" / name), np.round(depth_m * 1000).astype(np.uint16))
            cv2.imwrite(str(self.out / "masks" / name), mask.astype(np.uint8) * 255)
            if i == 0:
                cv2.imwrite(str(self.out / "0_mask.png"), mask.astype(np.uint8) * 255)

    def put(self, *item):
        self.q.put(item)

    def close(self):
        self.q.put(None)
        self.t.join()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="output folder (must not exist or be empty)")
    ap.add_argument("--serial", default=None)
    ap.add_argument("--width", type=int, default=1280, help="720p: more pixels on the object for SAM 3D")
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--zfar", type=float, default=2.0, help="drop depth beyond this (m)")
    ap.add_argument("--sam2", default="large", choices=list(SAM2_MODELS))
    ap.add_argument("--points", default="", help="'x,y;x,y' object points: start without clicking")
    ap.add_argument("--neg-points", default="", help="'x,y;x,y' background points")
    ap.add_argument("--frames", type=int, default=0, help="stop after this many frames (0 = press 's')")
    ap.add_argument("--warmup", type=int, default=30, help="frames to wait before an automatic start")
    ap.add_argument("--no-display", action="store_true")
    args = ap.parse_args()

    out = Path(args.out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty")
    pos, neg = parse_points(args.points), parse_points(args.neg_points)
    auto = bool(pos)
    if args.no_display and not (auto and args.frames):
        raise SystemExit("--no-display needs --points and --frames")
    show = not args.no_display

    clicks = {"pos": [list(p) for p in pos], "neg": [list(p) for p in neg], "dirty": auto}
    if show:
        cv2.namedWindow(WIN, cv2.WINDOW_AUTOSIZE)

        def on_mouse(event, x, y, _f, _p):
            if event == cv2.EVENT_LBUTTONDOWN:
                clicks["pos"].append([x, y]); clicks["dirty"] = True
            elif event == cv2.EVENT_RBUTTONDOWN:
                clicks["neg"].append([x, y]); clicks["dirty"] = True
        cv2.setMouseCallback(WIN, on_mouse)

    add_fpp_paths()
    src = RealSenseSource(args.serial, args.width, args.height, args.fps, args.zfar)
    print(f"[source] {src.name}")
    sam = Sam2Clicker(args.sam2)
    cutie = CutieTracker()

    writer, n_rec, seq, n_seen = None, 0, None, 0
    stamps, preview, mask = [], None, None
    t_start = None
    try:
        while True:
            item = src.read(seq)
            if item is None:
                print("[source] no frame"); break
            seq, bgr, depth, t = item
            n_seen += 1
            rgb = bgr[..., ::-1].copy()
            key = -1

            if writer is None:                       # ---------------- pick the object
                if clicks["dirty"] and clicks["pos"]:
                    preview = sam(rgb, clicks["pos"], clicks["neg"]); clicks["dirty"] = False
                elif not clicks["pos"]:
                    preview = None
                if show:
                    pts = [(p, True) for p in clicks["pos"]] + [(p, False) for p in clicks["neg"]]
                    cv2.imshow(WIN, draw_overlay(bgr, preview, points=pts, lines=[
                        ("left click object, right click background", (255, 255, 255)),
                        ("'s' start recording   'r' clear   'q' quit", (255, 255, 255))]))
                    key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                if key == ord("r"):
                    clicks["pos"], clicks["neg"], preview = [], [], None
                if key == ord("s") or (auto and n_seen > args.warmup):
                    if not clicks["pos"]:
                        print("[capture] click the object first"); continue
                    mask = sam(rgb, clicks["pos"], clicks["neg"])   # on exactly this frame
                    if mask is None or not mask.any():
                        print("[capture] empty mask, click again"); auto = False; continue
                    mask_d = int(((depth > 0) & mask).sum())
                    print(f"[capture] recording: mask {int(mask.sum())} px, {mask_d} with depth")
                    if mask_d < 0.5 * mask.sum():
                        print("[capture] !! less than half the mask has depth: too close / shiny / dark?")
                    out.mkdir(parents=True, exist_ok=True)
                    np.savetxt(out / "cam_K.txt", src.K)
                    writer = FrameWriter(out)
                    cutie.init(rgb, mask)
                    writer.put(0, bgr, depth, mask)
                    stamps.append(t); n_rec = 1; t_start = time.time()
                continue

            mask, _ = cutie.track(rgb)                # ---------------- recording
            writer.put(n_rec, bgr, depth, mask)
            stamps.append(t); n_rec += 1
            if show:
                fps = n_rec / max(time.time() - t_start, 1e-6)
                cv2.imshow(WIN, draw_overlay(bgr, mask, lines=[
                    (f"REC {n_rec} frames  {fps:4.1f} FPS", (0, 0, 255)),
                    ("'s' stop and save   'q' quit", (255, 255, 255))]))
                key = cv2.waitKey(1) & 0xFF
            if key in (ord("s"), ord("q")) or (args.frames and n_rec >= args.frames):
                break
    except KeyboardInterrupt:
        pass
    finally:
        src.close()
        if writer is not None:
            writer.close()
        if show:
            cv2.destroyAllWindows()

    if writer is None:
        print("[capture] nothing recorded"); return
    meta = {"camera": src.name, "K": src.K.tolist(), "depth_scale": src.depth_scale,
            "depth_png_unit": "mm", "frames": n_rec, "timestamps": stamps,
            "fps": n_rec / max(stamps[-1] - stamps[0], 1e-6) if n_rec > 1 else 0,
            "points": clicks["pos"], "neg_points": clicks["neg"]}
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    print(f"[capture] {n_rec} frames ({meta['fps']:.1f} FPS) -> {out}")
    print(f"[capture] next:  conda activate sam3d && python scripts/build_object_mesh.py {out}")


if __name__ == "__main__":
    main()
