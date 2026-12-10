#!/usr/bin/env python
"""
Object mesh + colors from one RGB-D frame and its mask, with SAM 3D Objects (the method of
github.com/Muyang-Shi/bookshelf-scene), at the object's real size, for FoundationPose++.

  capture DIR (scripts/capture_object.py)  ->  DIR/mesh/model.obj

SAM 3D Objects turns the image + mask into a full 3D object (the unseen back is generated). Here it
also gets the RealSense depth of that frame as its point map, so the result comes out in meters and
already placed in the camera frame. The script then
  1. fits it to the measured depth points (scaled ICP) to remove the remaining size/position error,
  2. paints the vertices the camera saw with the real image colors (what FoundationPose compares to),
  3. simplifies it, puts the origin at the center of its tight bounding box and writes
       model.obj / model.ply   the model, meters, object frame     -> fpp_realsense_track.py --mesh
       model_cam.ply           the same in the capture frame's camera frame
       T_cam_obj.txt           pose of the object in that frame
       sam3d_raw.glb           SAM 3D's own output (unit size, its object frame)
       preview.png             model drawn over the image + 3 turned views; check this
       info.json               fit residuals, size, settings

Run (conda activate sam3d):
  python scripts/build_object_mesh.py DIR                    # frame 0, its mask
  python scripts/build_object_mesh.py DIR --frame 40 --seeds 0,1,2   # best of 3 generations

RTX 5090 Laptop (24 GB): ~25-80 s to load, ~25-30 s per seed, ~16 GB peak (20 GB in nvidia-smi).

Tips: the bigger the object is in the image the better (crop + upsample to 518 px inside SAM 3D) --
capture at 1280x720 and close (D435 min ~0.3 m at 720p). The visible side is accurate, the back is
generated: show the camera the side that matters.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
S3D = ROOT / "third_party" / "sam-3d-objects"
GLB_TO_LOCAL = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], dtype=np.float64)  # SAM 3D: glb (Y-up) -> its Z-up frame


# =============================================================================== input
def sorted_frames(folder):
    files = [f for f in os.listdir(folder) if f.endswith(".png")]
    return sorted(files, key=lambda f: int("".join(c for c in Path(f).stem if c.isdigit()) or 0))


def load_frame(cap, idx):
    cap = Path(cap)
    names = sorted_frames(cap / "color")
    if not names:
        raise SystemExit(f"no frames in {cap / 'color'}")
    name = names[idx]
    bgr = cv2.imread(str(cap / "color" / name))
    depth = cv2.imread(str(cap / "depth" / name), -1).astype(np.float32) / 1000.0
    mpath = cap / "masks" / name
    if not mpath.is_file():
        if idx != 0:
            raise SystemExit(f"no mask for frame {idx} ({mpath})")
        mpath = cap / "0_mask.png"
    mask = cv2.imread(str(mpath), 0) > 0
    K = np.loadtxt(cap / "cam_K.txt").reshape(3, 3)
    return bgr[..., ::-1].copy(), depth, mask, K, name


def backproject(depth, K):
    """Camera-frame points (OpenCV: x right, y down, z forward) for every pixel; NaN where no depth."""
    H, W = depth.shape
    u, v = np.meshgrid(np.arange(W), np.arange(H))
    z = depth.astype(np.float64)
    pts = np.stack([(u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z], axis=-1)
    pts[z <= 0] = np.nan
    return pts


def object_points(depth, mask, K, erode=3):
    """Measured points of the object: mask shrunk away from the (noisy) silhouette, depth outliers cut."""
    m = cv2.erode(mask.astype(np.uint8), np.ones((2 * erode + 1,) * 2, np.uint8)) > 0
    if m.sum() < 50:
        m = mask
    pts = backproject(depth, K)[m & (depth > 0)]
    if len(pts) < 20:
        raise SystemExit("fewer than 20 mask pixels have depth -- object too close, too dark or too shiny?")
    z = pts[:, 2]
    med = np.median(z)
    mad = np.median(np.abs(z - med)) + 1e-4
    return pts[np.abs(z - med) < max(6 * mad, 0.02)]


# =============================================================================== SAM 3D
def load_sam3d(config, compile_model=False):
    os.environ.setdefault("CUDA_HOME", os.environ.get("CONDA_PREFIX", ""))
    os.environ["LIDRA_SKIP_INIT"] = "true"
    import builtins
    import shutil
    import subprocess

    from hydra.utils import get_method, instantiate
    from omegaconf import OmegaConf
    import sam3d_objects  # noqa: F401  (registers its resolvers)

    try:  # xformers' FlashAttention-3 kernel is Hopper-only and crashes on RTX 50xx (sm_120)
        from xformers.ops.fmha import dispatch
        dispatch._set_use_fa3(False)
    except ImportError:
        pass
    cfg = OmegaConf.load(config)
    cfg.rendering_engine = "pytorch3d"
    cfg.compile_model = compile_model
    cfg.workspace_dir = os.path.dirname(config)
    cfg.depth_model = None   # its MoGe monocular depth is only used when no point map is given; we give one
    # Same guard as upstream notebook/inference.py: the config may only instantiate model code.
    allowed = {"sam3d_objects", "torch", "torchvision", "moge"}
    banned = {builtins.exec, builtins.eval, builtins.__import__, os.system, os.remove, os.rmdir,
              os.unlink, os.rename, os.chdir, shutil.rmtree, shutil.move, subprocess.Popen}

    def check(node):
        if isinstance(node, dict) or OmegaConf.is_dict(node):
            for k, v in node.items():
                if k == "_target_":
                    if str(v).split(".", 1)[0] not in allowed or get_method(str(v)) in banned:
                        raise SystemExit(f"refusing config target {v}")
                else:
                    check(v)
        elif isinstance(node, list) or OmegaConf.is_list(node):
            for v in node:
                check(v)
    check(OmegaConf.to_container(cfg, resolve=False))
    return instantiate(cfg)


def run_sam3d(pipe, rgb, mask, depth, K, seed):
    import torch
    from pytorch3d.transforms import quaternion_to_matrix
    from sam3d_objects.data.dataset.tdfy.transforms_3d import compose_transform

    rgba = np.concatenate([rgb, mask[..., None].astype(np.uint8) * 255], axis=-1)
    pm = backproject(depth, K)
    pm[..., :2] *= -1                                   # OpenCV -> PyTorch3D camera (x left, y up)
    pm = torch.from_numpy(pm.astype(np.float32))
    out = pipe.run(rgba, None, seed, stage1_only=False, with_mesh_postprocess=False,
                   with_texture_baking=False, with_layout_postprocess=False, use_vertex_color=True,
                   stage1_inference_steps=None, pointmap=pm)
    glb = out["glb"]
    if glb is None:
        raise SystemExit("SAM 3D returned no mesh")
    # its object frame -> camera, exactly as its own layout code does (scale, rotate, translate)
    rot = out["rotation"].reshape(1, 4).float()
    tfm = compose_transform(scale=out["scale"].reshape(1, 3).float(), rotation=quaternion_to_matrix(rot),
                            translation=out["translation"].reshape(1, 3).float())
    v_local = torch.from_numpy(np.asarray(glb.vertices) @ GLB_TO_LOCAL.T).float().to(rot.device)
    v_cam = tfm.transform_points(v_local[None])[0].double().cpu().numpy()
    v_cam[:, :2] *= -1                                  # PyTorch3D -> OpenCV camera
    import trimesh
    colors = np.asarray(glb.visual.vertex_colors)[:, :3]
    mesh = trimesh.Trimesh(v_cam, np.asarray(glb.faces), vertex_colors=colors, process=False)
    return mesh, glb, float(out["scale"].reshape(-1)[0])


# =============================================================================== fitting
def umeyama(src, dst, with_scale):
    mu_s, mu_d = src.mean(0), dst.mean(0)
    xs, xd = src - mu_s, dst - mu_d
    U, S, Vt = np.linalg.svd(xd.T @ xs / len(src))
    D = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        D[2, 2] = -1
    R = U @ D @ Vt
    s = (S * np.diag(D)).sum() / (xs ** 2).sum(1).mean() if with_scale else 1.0
    return s, R, mu_d - s * R @ mu_s


def fit_to_points(mesh, obs, with_scale=True, iters=40, max_scale_change=0.25):
    """Similarity ICP: measured points -> nearest model surface. Each measured point pulls the model
    toward it, so the unseen (generated) back of the model does not bias the fit."""
    from scipy.spatial import cKDTree
    import trimesh
    surf, _ = trimesh.sample.sample_surface(mesh, 60000, seed=0)
    rng = np.random.default_rng(0)
    obs = obs[rng.choice(len(obs), min(len(obs), 8000), replace=False)]
    s_tot, R_tot, t_tot = 1.0, np.eye(3), np.zeros(3)
    cur = surf.copy()
    d0 = None
    for it in range(iters):
        d, j = cKDTree(cur).query(obs)
        if d0 is None:
            d0 = d.copy()
        keep = d <= np.quantile(d, 0.85)
        s, R, t = umeyama(cur[j[keep]], obs[keep], with_scale)
        s_new = s * s_tot
        if abs(s_new - 1) > max_scale_change:          # do not let ICP blow the size up/down
            s = np.clip(s_new, 1 - max_scale_change, 1 + max_scale_change) / s_tot
            s_new = s * s_tot
        cur = s * cur @ R.T + t
        s_tot, R_tot, t_tot = s_new, R @ R_tot, s * R @ t_tot + t
        if np.linalg.norm(t) < 1e-5 and abs(s - 1) < 1e-5 and np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)) < 1e-4:
            break
    d, _ = cKDTree(cur).query(obs)
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = s_tot * R_tot, t_tot
    return T, s_tot, np.median(d0), np.median(d), np.quantile(d, 0.9)


def residual(mesh, obs):
    from scipy.spatial import cKDTree
    import trimesh
    surf, _ = trimesh.sample.sample_surface(mesh, 60000, seed=0)
    d, _ = cKDTree(surf).query(obs)
    return np.median(d), np.quantile(d, 0.9)


def project(v, K):
    z = np.clip(v[:, 2], 1e-4, None)
    return np.stack([K[0, 0] * v[:, 0] / z + K[0, 2], K[1, 1] * v[:, 1] / z + K[1, 2]], -1)


def raster(mesh, K, shape, T=None, bg=None, shade=False):
    """Painter's-algorithm render (far faces first, back faces culled): (color image, silhouette)."""
    v = np.asarray(mesh.vertices, dtype=np.float64)
    if T is not None:
        v = v @ T[:3, :3].T + T[:3, 3]
    f = np.asarray(mesh.faces)
    tri = v[f]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    view = -tri.mean(1)
    view /= np.linalg.norm(view, axis=1, keepdims=True)
    cosv = (n * view).sum(1)
    front = cosv > 0
    col = np.asarray(mesh.visual.vertex_colors)[:, :3][f].mean(1)
    if shade:
        col = col * (0.55 + 0.45 * np.clip(cosv, 0, 1))[:, None]
    H, W = shape
    img = np.full((H, W, 3), 255, np.uint8) if bg is None else bg.copy()
    sil = np.zeros((H, W), np.uint8)
    uv = np.round(project(v, K) * 16).astype(np.int32)[f]       # 4 bits subpixel
    order = np.argsort(-tri[:, :, 2].mean(1))
    for k in order[front[order]]:
        cv2.fillConvexPoly(img, uv[k], tuple(int(c) for c in col[k]), lineType=cv2.LINE_8, shift=4)
        cv2.fillConvexPoly(sil, uv[k], 1, lineType=cv2.LINE_8, shift=4)
    return img, sil > 0


def silhouette(mesh, K, shape):
    return raster(mesh, K, shape)[1]


def bilinear(img, x, y):
    H, W = img.shape[:2]
    x = np.clip(x, 0, W - 1.001); y = np.clip(y, 0, H - 1.001)
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    fx, fy = (x - x0)[:, None], (y - y0)[:, None]
    im = img.astype(np.float32)
    top = im[y0, x0] * (1 - fx) + im[y0, x0 + 1] * fx
    bot = im[y0 + 1, x0] * (1 - fx) + im[y0 + 1, x0 + 1] * fx
    return np.round(top * (1 - fy) + bot * fy).astype(np.uint8)


def recolor_visible(mesh, rgb, depth, mask, K, tol=0.006):
    """Vertices the camera saw (inside the mask, in front, depth agrees) take the measured color."""
    v = np.asarray(mesh.vertices)
    n = np.asarray(mesh.vertex_normals)
    H, W = depth.shape
    u, w = project(v, K).T
    ui, wi = np.round(u).astype(int), np.round(w).astype(int)
    inside = (ui >= 0) & (ui < W) & (wi >= 0) & (wi < H)
    m = cv2.erode(mask.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    vis = np.zeros(len(v), bool)
    idx = np.nonzero(inside)[0]
    d = depth[wi[idx], ui[idx]]
    facing = (n[idx] * -v[idx]).sum(1) / np.linalg.norm(v[idx], axis=1) > 0.25
    vis[idx] = m[wi[idx], ui[idx]] & (d > 0) & (np.abs(d - v[idx, 2]) < np.maximum(tol, 0.015 * d)) & facing
    if vis.any():
        col = bilinear(rgb, u[vis], w[vis])
        vc = np.asarray(mesh.visual.vertex_colors).copy()
        vc[vis, :3] = col
        mesh.visual.vertex_colors = vc
    return int(vis.sum())


def simplify(mesh, faces):
    """Quadric decimation, then each new vertex takes the color of the nearest original vertex."""
    import open3d as o3d
    import trimesh
    from scipy.spatial import cKDTree
    if len(mesh.faces) <= faces:
        return mesh
    om = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(np.asarray(mesh.vertices)),
                                   o3d.utility.Vector3iVector(np.asarray(mesh.faces)))
    om = om.simplify_quadric_decimation(target_number_of_triangles=int(faces))
    om.remove_degenerate_triangles(); om.remove_unreferenced_vertices()
    v = np.asarray(om.vertices)
    _, j = cKDTree(np.asarray(mesh.vertices)).query(v)
    return trimesh.Trimesh(v, np.asarray(om.triangles), vertex_colors=np.asarray(mesh.visual.vertex_colors)[j],
                           process=False)


def keep_largest_part(mesh):
    parts = mesh.split(only_watertight=False)
    if len(parts) <= 1:
        return mesh
    return max(parts, key=lambda p: len(p.faces))


# =============================================================================== preview
def preview(mesh_cam, rgb, mask, K, path, title):
    H, W = mask.shape
    ys, xs = np.nonzero(mask | silhouette(mesh_cam, K, mask.shape))
    cx, cy = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2
    half = int(max(xs.max() - xs.min(), ys.max() - ys.min()) * 0.8) + 8
    x0, y0 = int(max(cx - half, 0)), int(max(cy - half, 0))
    x1, y1 = int(min(cx + half, W)), int(min(cy + half, H))

    def crop(img):
        return cv2.resize(img[y0:y1, x0:x1], (320, int(320 * (y1 - y0) / max(x1 - x0, 1))),
                          interpolation=cv2.INTER_NEAREST)
    over, sil = raster(mesh_cam, K, mask.shape, bg=(rgb * 0.35).astype(np.uint8))
    edge = cv2.Canny(sil.astype(np.uint8) * 255, 50, 150) > 0
    over[edge] = (0, 255, 0)
    tiles = [crop(rgb), crop(over)]
    center = mesh_cam.bounding_box.centroid
    for yaw in (90, 180, 270):
        Rz = cv2.Rodrigues(np.array([0, np.radians(yaw), 0]))[0]
        T = np.eye(4); T[:3, :3] = Rz; T[:3, 3] = center - Rz @ center
        tiles.append(crop(raster(mesh_cam, K, mask.shape, T=T, shade=True)[0]))
    h = max(t.shape[0] for t in tiles)
    tiles = [cv2.copyMakeBorder(t, 0, h - t.shape[0], 0, 4, cv2.BORDER_CONSTANT, value=(255, 255, 255)) for t in tiles]
    img = np.hstack(tiles)
    img = cv2.copyMakeBorder(img, 26, 0, 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    labels = ["input", "model on image (green: outline)", "turned 90", "turned 180", "turned 270"]
    for i, lab in enumerate(labels):
        cv2.putText(img, lab, (6 + i * 324, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
    cv2.putText(img, title, (6, img.shape[0] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 160), 1)
    cv2.imwrite(str(path), img[..., ::-1])


# =============================================================================== main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("capture", help="folder from capture_object.py (color/, depth/, masks/ or 0_mask.png, cam_K.txt)")
    ap.add_argument("--frame", type=int, default=0, help="which frame to build from (index in color/)")
    ap.add_argument("--out", default=None, help="output folder (default CAPTURE/mesh)")
    ap.add_argument("--seeds", default="42", help="comma list; several = generate several, keep the best fit")
    ap.add_argument("--fix-scale", action="store_true", help="trust SAM 3D's size, fit only the pose")
    ap.add_argument("--no-fit", action="store_true", help="keep SAM 3D's placement as is")
    ap.add_argument("--no-recolor", action="store_true", help="keep SAM 3D's colors on the visible side")
    ap.add_argument("--faces", type=int, default=200000,
                    help="simplify to at most this many triangles (colors live on vertices: keep it high)")
    ap.add_argument("--config", default=str(S3D / "checkpoints" / "hf" / "pipeline.yaml"))
    args = ap.parse_args()

    cap = Path(args.capture)
    out = Path(args.out) if args.out else cap / "mesh"
    out.mkdir(parents=True, exist_ok=True)
    rgb, depth, mask, K, name = load_frame(cap, args.frame)
    obs = object_points(depth, mask, K)
    ys, xs = np.nonzero(mask)
    print(f"[input] {cap}/color/{name}: {rgb.shape[1]}x{rgb.shape[0]}, object {xs.max() - xs.min() + 1}x"
          f"{ys.max() - ys.min() + 1} px, {len(obs)} depth points at {np.median(obs[:, 2]):.3f} m")
    if max(xs.max() - xs.min(), ys.max() - ys.min()) < 120:
        print("[input] !! the object is small in the image -- a closer / 1280x720 capture gives a better model")

    if not Path(args.config).is_file():
        raise SystemExit(f"SAM 3D checkpoints missing ({args.config}); see setup_sam3d_env.sh")
    sys.path.insert(0, str(S3D))
    import torch
    import trimesh
    t0 = time.time()
    pipe = load_sam3d(args.config)
    print(f"[sam3d] loaded in {time.time() - t0:.0f} s")

    best = None
    for seed in [int(s) for s in args.seeds.split(",") if s.strip()]:
        t0 = time.time()
        with torch.no_grad():
            mesh, glb, s3d_scale = run_sam3d(pipe, rgb, mask, depth, K, seed)
        mesh = keep_largest_part(mesh)
        sil = silhouette(mesh, K, mask.shape)
        iou0 = (sil & mask).sum() / max((sil | mask).sum(), 1)
        if args.no_fit:
            r1, r90 = residual(mesh, obs)
            s, r0 = 1.0, r1
        else:
            T, s, r0, r1, r90 = fit_to_points(mesh, obs, with_scale=not args.fix_scale)
            mesh.apply_transform(T)
        sil = silhouette(mesh, K, mask.shape)
        iou = (sil & mask).sum() / max((sil | mask).sum(), 1)
        ext = mesh.bounding_box_oriented.primitive.extents
        print(f"[sam3d] seed {seed}: {time.time() - t0:.0f} s, peak GPU {torch.cuda.max_memory_allocated() / 2**30:.1f} GB, "
              f"{len(mesh.faces)} faces | fit: scale x{s:.3f}, "
              f"median dist {r0 * 1000:.1f} -> {r1 * 1000:.1f} mm (90%: {r90 * 1000:.1f}) | mask IoU "
              f"{iou0:.2f} -> {iou:.2f} | size {ext[0] * 100:.1f} x {ext[1] * 100:.1f} x {ext[2] * 100:.1f} cm")
        score = r1 - 0.01 * iou                         # depth fit first, silhouette breaks ties
        if best is None or score < best["score"]:
            best = dict(score=score, mesh=mesh, glb=glb, seed=seed, s=s, r0=r0, r1=r1, r90=r90, iou0=iou0,
                        iou=iou, s3d_scale=s3d_scale)
        torch.cuda.empty_cache()

    mesh = best["mesh"]
    n_vis = 0 if args.no_recolor else recolor_visible(mesh, rgb, depth, mask, K)
    mesh = simplify(mesh, args.faces)
    to_origin, extents = trimesh.bounds.oriented_bounds(mesh)
    T_cam_obj = np.linalg.inv(to_origin)
    model = mesh.copy()
    model.apply_transform(to_origin)

    best["glb"].export(out / "sam3d_raw.glb")
    mesh.export(out / "model_cam.ply")
    model.export(out / "model.ply")
    model.export(out / "model.obj")
    np.savetxt(out / "T_cam_obj.txt", T_cam_obj)
    title = (f"seed {best['seed']}  fit {best['r1'] * 1000:.1f} mm  IoU {best['iou']:.2f}  "
             f"{extents[0] * 100:.1f}x{extents[1] * 100:.1f}x{extents[2] * 100:.1f} cm")
    preview(mesh, rgb, mask, K, out / "preview.png", title)
    info = {"capture": str(cap), "frame": args.frame, "frame_file": name, "seed": best["seed"],
            "extents_m": extents.tolist(), "faces": int(len(model.faces)),
            "fit": {"scale_factor": best["s"], "median_dist_mm_before": best["r0"] * 1000,
                    "median_dist_mm": best["r1"] * 1000, "p90_dist_mm": best["r90"] * 1000,
                    "mask_iou_before": best["iou0"], "mask_iou": best["iou"], "fix_scale": args.fix_scale},
            "recolored_vertices": n_vis, "K": K.tolist()}
    (out / "info.json").write_text(json.dumps(info, indent=1))
    print(f"[done] {out}/model.obj: {extents[0] * 100:.1f} x {extents[1] * 100:.1f} x {extents[2] * 100:.1f} cm, "
          f"{len(model.faces)} faces, fit {best['r1'] * 1000:.1f} mm, mask IoU {best['iou']:.2f}")
    print(f"[done] check {out}/preview.png, then (conda activate foundationpose):\n"
          f"       python scripts/fpp_realsense_track.py --mesh {out}/model.obj")


if __name__ == "__main__":
    main()
