#!/usr/bin/env python
"""Camera -> palm calibration from the AprilTag on the hand stand.

  python scripts/sim2real/calib_tag.py --bundle data/policies/inhand_sim2real_v3 --out data/calib/cam_palm.json

The tag (AprilTag 36h11 = OpenCV DICT_APRILTAG_36h11, ID 0, 48 mm black square) is stuck centred on
the stand's 62 mm plate with the code's top edge pointing down the slope (toward the palm). Its pose
on the plate comes from the stand CAD via the bundle (Bundle.T_palm_tag), so

    T_cam_palm = T_cam_tag @ inv(T_palm_tag)

Checks (the stand stands on the table; the palm faces straight up):
  * every frame sees exactly one ID 0, reprojection error small;
  * the tag normal makes 52 deg with the table normal fitted in depth (CAD: 52.0);
  * the palm normal (+x) is parallel to the table normal; the tabletop is where the CAD puts it.
Writes the JSON and an overlay image (<out>.png): palm axes and the stand plate outline.
Keep the camera fixed afterwards; run_inhand_rotation.py re-checks the tag while it runs.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from inhand_policy import Bundle  # noqa: E402

TAG_DICT = cv2.aruco.DICT_APRILTAG_36h11
TABLETOP_PALM_X = -0.11393  # tabletop (stand base) along the palm normal, from the mount CAD


def tag_detector():
    p = cv2.aruco.DetectorParameters()
    p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    return cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(TAG_DICT), p)


def tag_object_points(size_m):
    h = size_m / 2
    return np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]], np.float64)


def solve_tag(corners, K, size_m):
    obj = tag_object_points(size_m)
    _, rv, tv = cv2.solvePnP(obj, corners.astype(np.float64), K, np.zeros(5), flags=cv2.SOLVEPNP_IPPE_SQUARE)
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = cv2.Rodrigues(rv)[0], tv.ravel()
    proj, _ = cv2.projectPoints(obj, rv, tv, K, np.zeros(5))
    return T, float(np.linalg.norm(proj.reshape(4, 2) - corners, axis=1).mean())


def refine_tag_with_depth(T_pnp, corners, depth_m, K, shrink=0.8, min_pts=200):
    """Tag pose with the plane normal taken from the (colour-aligned) depth image.

    The tilt of a small tag is the weak part of PnP: on 2026-12-14 the 48 mm tag at ~0.35 m (68 px)
    was 6 deg off the depth-measured plate normal, consistently over frames, which put the palm (and
    the block) ~15 mm off sideways; the error changes with the viewing angle. Here
    z = depth-plane normal (sign as PnP z), x = PnP x projected onto the plane (the in-plane rotation
    from the tag edges is reliable), origin = the ray through the PnP centre met with the plane.
    Returns (T, n_depth_points, tilt_change_deg); (T_pnp, 0, nan) without enough depth."""
    m = np.zeros(depth_m.shape, np.uint8)
    c = corners.mean(0)
    cv2.fillConvexPoly(m, ((corners - c) * shrink + c).astype(np.int32), 1)
    v, u = np.nonzero((m > 0) & (depth_m > 0.05) & np.isfinite(depth_m))
    if len(v) < min_pts:
        return T_pnp, 0, float("nan")
    z = depth_m[v, u]
    X = np.stack([(u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z], 1)
    cen = np.median(X, 0)
    for _ in range(2):                               # plane fit with outlier rejection
        n = np.linalg.svd(X - cen, full_matrices=False)[2][2]
        r = np.abs((X - cen) @ n)
        X = X[r < max(0.002, 2.5 * np.median(r))]
        cen = X.mean(0)
    n = np.linalg.svd(X - cen, full_matrices=False)[2][2]
    if n @ T_pnp[:3, 2] < 0:
        n = -n
    x = T_pnp[:3, 0] - (T_pnp[:3, 0] @ n) * n
    x /= np.linalg.norm(x)
    T = np.eye(4)
    T[:3, 0], T[:3, 1], T[:3, 2] = x, np.cross(n, x), n
    d = T_pnp[:3, 3] / np.linalg.norm(T_pnp[:3, 3])
    T[:3, 3] = d * (n @ cen) / (n @ d)
    return T, len(X), float(np.degrees(np.arccos(np.clip(n @ T_pnp[:3, 2], -1, 1))))


def find_tag(det, bgr, tag_id):
    """Corners of the largest tag with this id, and how many tags with the id were seen."""
    c, ids, _ = det.detectMarkers(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))
    if ids is None:
        return None, 0
    cand = [cc.reshape(4, 2) for cc, i in zip(c, ids.ravel()) if i == tag_id]
    if not cand:
        return None, 0
    return max(cand, key=lambda q: cv2.contourArea(q.astype(np.float32))), len(cand)


def fit_table(depth_m, K):
    """RANSAC plane over the bottom third of the image; normal points to the camera side."""
    H, W = depth_m.shape
    vv, uu = np.mgrid[int(0.67 * H):H - 2:2, int(0.03 * W):int(0.97 * W):2]
    z = depth_m[vv, uu]
    ok = (z > 0.15) & (z < 2.0)
    P = np.stack([(uu[ok] - K[0, 2]) * z[ok] / K[0, 0], (vv[ok] - K[1, 2]) * z[ok] / K[1, 1], z[ok]], 1)
    if len(P) < 500:
        return None
    rng = np.random.default_rng(0)
    best = None
    for _ in range(400):
        s = P[rng.choice(len(P), 3, replace=False)]
        n = np.cross(s[1] - s[0], s[2] - s[0])
        if np.linalg.norm(n) < 1e-12:
            continue
        n /= np.linalg.norm(n)
        inl = np.abs((P - s[0]) @ n) < 0.003
        if best is None or inl.sum() > best.sum():
            best = inl
    Q = P[best]
    c = Q.mean(0)
    n = np.linalg.svd(Q - c, full_matrices=False)[2][-1]
    n = n if n @ (-c) > 0 else -n
    return dict(centre=c, normal=n, inliers=int(best.sum()), frac=float(best.mean()),
                rms_mm=float(np.sqrt((((Q - c) @ n) ** 2).mean()) * 1000))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bundle", default="data/policies/inhand_sim2real_v3")
    ap.add_argument("--out", default="data/calib/cam_palm.json")
    ap.add_argument("--tag-id", type=int, default=0)
    ap.add_argument("--tag-size-m", type=float, default=0.048)
    ap.add_argument("--tag-top-upslope", action="store_true",
                    help="the code's top edge points UP the plate's slope (default: down, toward the palm)")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--frames", type=int, default=60)
    ap.add_argument("--serial", default=None)
    args = ap.parse_args()

    import pyrealsense2 as rs

    bundle = Bundle.load(args.bundle)
    T_palm_tag = bundle.T_palm_tag(top_downslope=not args.tag_top_upslope)

    pipe, cfg = rs.pipeline(), rs.config()
    if args.serial:
        cfg.enable_device(args.serial)
    cfg.enable_stream(rs.stream.color, args.width, args.height, rs.format.bgr8, 30)
    cfg.enable_stream(rs.stream.depth, args.width, args.height, rs.format.z16, 30)
    prof = pipe.start(cfg)
    align = rs.align(rs.stream.color)
    dev = prof.get_device()
    serial = dev.get_info(rs.camera_info.serial_number)
    scale = dev.first_depth_sensor().get_depth_scale()
    it = prof.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
    K = np.array([[it.fx, 0, it.ppx], [0, it.fy, it.ppy], [0, 0, 1.0]])
    det = tag_detector()
    corners, depths, multi = [], [], 0
    try:
        for _ in range(45):
            pipe.wait_for_frames()
        for _ in range(args.frames):
            f = align.process(pipe.wait_for_frames())
            bgr = np.asanyarray(f.get_color_frame().get_data()).copy()
            depths.append(np.asanyarray(f.get_depth_frame().get_data()).copy())
            c, n = find_tag(det, bgr, args.tag_id)
            multi = max(multi, n)
            if c is not None:
                corners.append(c)
    finally:
        pipe.stop()
    if len(corners) < 0.9 * args.frames:
        raise SystemExit(f"tag {args.tag_id} seen in only {len(corners)}/{args.frames} frames")
    if multi > 1:
        print(f"!! {multi} tags with ID {args.tag_id} in view; using the largest. Remove the others.")
    cc = np.mean(corners, 0)
    T_cam_tag, reproj = solve_tag(cc, K, args.tag_size_m)
    jitter = np.std([solve_tag(c, K, args.tag_size_m)[0][:3, 3] for c in corners], 0) * 1000
    T_cam_palm = T_cam_tag @ np.linalg.inv(T_palm_tag)
    side_px = float(np.linalg.norm(np.roll(cc, -1, 0) - cc, axis=1).mean())
    print(f"camera {serial} {args.width}x{args.height}; tag {side_px:.0f} px at {np.linalg.norm(T_cam_tag[:3, 3]):.3f} m, "
          f"reprojection {reproj:.2f} px, jitter {np.round(jitter, 2)} mm")

    checks = {"tag_px": side_px, "reprojection_px": reproj, "tag_distance_m": float(np.linalg.norm(T_cam_tag[:3, 3]))}
    dep = np.median(np.stack(depths), 0).astype(np.float32) * scale
    table = fit_table(dep, K)
    if table is not None:
        nt = table["normal"]
        tilt_tag = np.degrees(np.arccos(np.clip(T_cam_tag[:3, 2] @ nt, -1, 1)))
        tilt_palm = np.degrees(np.arccos(np.clip(T_cam_palm[:3, 0] @ nt, -1, 1)))
        top = (T_cam_palm[:3, :3] @ np.array([TABLETOP_PALM_X, 0, 0]) + T_cam_palm[:3, 3] - table["centre"]) @ nt
        print(f"table: {table['inliers']} pts ({table['frac']:.0%}), rms {table['rms_mm']:.1f} mm; tag normal vs table "
              f"{tilt_tag:.2f} deg (CAD 52.00); palm normal vs table {tilt_palm:.2f} deg (CAD 0); "
              f"CAD tabletop {top * 1000:+.1f} mm from the measured table")
        checks.update(table_tag_angle_deg=float(tilt_tag), palm_normal_vs_table_deg=float(tilt_palm),
                      tabletop_offset_mm=float(top * 1000), table_rms_mm=table["rms_mm"])
        if abs(tilt_tag - 52.0) > 3.0 or tilt_palm > 3.0:
            print("!! the tag pose does not match the stand CAD: wrong tag orientation (--tag-top-upslope?), "
                  "tag not on the plate, or the table fit picked another surface. Check the overlay image.")
    else:
        print("(no table in the bottom third of the image: skipped the table checks)")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "T_cam_palm": T_cam_palm.tolist(), "T_cam_tag": T_cam_tag.tolist(), "T_palm_tag": T_palm_tag.tolist(),
        "K": K.tolist(), "width": args.width, "height": args.height, "camera_serial": serial,
        "tag": {"dictionary": "DICT_APRILTAG_36h11", "id": args.tag_id, "size_m": args.tag_size_m,
                "top": "upslope" if args.tag_top_upslope else "downslope"},
        "bundle": str(args.bundle), "time": time.strftime("%Y-%m-%d %H:%M:%S"), "checks": checks}, indent=1))
    print(f"wrote {out}")

    # overlay: palm axes (x red = palm normal, y green = thumb side, z blue = fingers) and the plate outline
    pipe2, cfg2 = rs.pipeline(), rs.config()
    if args.serial:
        cfg2.enable_device(args.serial)
    cfg2.enable_stream(rs.stream.color, args.width, args.height, rs.format.bgr8, 30)
    pipe2.start(cfg2)
    try:
        for _ in range(15):
            img = np.asanyarray(pipe2.wait_for_frames().get_color_frame().get_data()).copy()
    finally:
        pipe2.stop()
    rv = cv2.Rodrigues(T_cam_palm[:3, :3])[0]
    cv2.drawFrameAxes(img, K, np.zeros(5), rv, T_cam_palm[:3, 3], 0.05, 2)
    s = bundle.arrays["tag_plate_size"] / 2
    up, n = bundle.arrays["tag_plate_upslope"], bundle.arrays["tag_plate_normal"]
    side = np.cross(n, up)
    c0 = bundle.arrays["tag_plate_centre"]
    pts = np.array([c0 + a * s[0] * side + b * s[1] * up for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
    pc = (T_cam_palm[:3, :3] @ pts.T).T + T_cam_palm[:3, 3]
    uv = (K @ pc.T).T
    cv2.polylines(img, [np.round(uv[:, :2] / uv[:, 2:]).astype(np.int32)], True, (0, 255, 255), 2, cv2.LINE_AA)
    cv2.imwrite(str(out.with_suffix(".png")), img)
    print(f"overlay -> {out.with_suffix('.png')}  (yellow = stand plate from CAD, axes = palm frame)")


if __name__ == "__main__":
    main()
