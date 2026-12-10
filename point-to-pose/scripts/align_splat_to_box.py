"""
Align a trained Gaussian splat of a box-shaped object so its faces are the object axes.

train_gaussians.py PCA-aligns the splat, which is ill-defined for a cube (all three
extents about equal), so the axes come out tilted. This script estimates the box's face
directions from the surfel normals and rotates the splat so the faces are normal to x/y/z
and the origin sits at the box centre.

Face directions (default --method volume): the rotation whose robust bounding box of the
gaussian centres is tightest, seeded by a surfel-normal fit. Normal fit (--method normals):
each 2DGS surfel's normal is its local z-axis (3DGS: its thinnest axis).
On a box they cluster into three orthogonal directions, so we find the rotation R that
maximises sum_i w_i * sum_a (R n_i)_a^4 (largest when every normal lies on an axis),
weighted by opacity * surfel area.

A cube has 24 equally valid axis assignments. By default we keep the one closest to the
input frame; reorder with --axis-order extent, then adjust with --extra-rot after viewing.

Output (next to the input unless --out is given):
  <name>_aligned.pt         same format as gaussians.pt (means/quats/scales/opacities/sh0/shN)
  <name>_box_alignment.npy  4x4 T with  x_aligned = T @ x_input
  <name>_aligned_views.png  before/after renders from +-x, +-y, +-z

Run (from point-to-pose/):
    python scripts/align_splat_to_box.py debug/realsense_box/gaussians.pt
    python scripts/align_splat_to_box.py debug/realsense_box/gaussians.pt --extra-rot x90,z-90
then set model_tracking.params.gsplat_path to the *_aligned.pt file.
"""

import argparse
import itertools
import math
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation as Rot

REPO = Path(__file__).resolve().parents[1]


# ----------------------------------------------------------------------------- normals
def surfel_normals_and_weights(splats, model, min_opacity):
    quats = splats["quats"].double().numpy()  # wxyz (gsplat)
    quats = quats / (np.linalg.norm(quats, axis=1, keepdims=True) + 1e-12)
    Rg = Rot.from_quat(quats[:, [1, 2, 3, 0]]).as_matrix()  # [N, 3, 3], columns = local axes
    scales = np.exp(splats["scales"].double().numpy())
    opac = 1.0 / (1.0 + np.exp(-splats["opacities"].double().numpy()))

    if model == "2dgs":
        normal_axis = np.full(len(quats), 2)
        area = scales[:, 0] * scales[:, 1]
    else:
        normal_axis = np.argmin(scales, axis=1)
        s_sorted = np.sort(scales, axis=1)
        area = s_sorted[:, 1] * s_sorted[:, 2]
    normals = Rg[np.arange(len(quats)), :, normal_axis]

    w = opac * area
    keep = opac >= min_opacity
    return normals[keep], w[keep] / w[keep].sum()


def manhattan_score(R, normals, w):
    return float(np.sum(w * np.sum((normals @ R.T) ** 4, axis=1)))


def fit_box_rotation(normals, w, n_samples=20000, seed=0):
    """Rotation R (3x3) mapping input directions onto box axes: n_box = R @ n."""
    cands = Rot.random(n_samples, random_state=seed).as_matrix()
    rn = np.einsum("kij,nj->kni", cands, normals)  # [K, N, 3]
    scores = np.einsum("n,kn->k", w, np.sum(rn**4, axis=2))
    best = np.argsort(scores)[-8:]  # refine a few top seeds

    def neg(rv):
        return -manhattan_score(Rot.from_rotvec(rv).as_matrix(), normals, w)

    results = [minimize(neg, Rot.from_matrix(cands[i]).as_rotvec(), method="Nelder-Mead",
                        options={"xatol": 1e-6, "fatol": 1e-9, "maxiter": 4000}) for i in best]
    rv = min(results, key=lambda r: r.fun).x
    return Rot.from_rotvec(rv).as_matrix()


def robust_volume(R, pts, lo=2.0, hi=98.0):
    r = pts @ R.T
    return float(np.prod(np.percentile(r, hi, axis=0) - np.percentile(r, lo, axis=0)))


def fit_min_volume_rotation(pts, seeds, n_random=300, seed=0):
    """Rotation whose robust (2-98%) axis-aligned bounding box of pts has minimum volume:
    for a box-shaped object this aligns the faces with the axes, and unlike surfel normals
    it does not depend on every face being reconstructed sharply."""
    cands = list(seeds) + list(Rot.random(n_random, random_state=seed).as_matrix())
    vols = [robust_volume(R, pts) for R in cands]

    def neg(rv):
        return robust_volume(Rot.from_rotvec(rv).as_matrix(), pts)

    results = [minimize(neg, Rot.from_matrix(cands[i]).as_rotvec(), method="Nelder-Mead",
                        options={"xatol": 1e-5, "fatol": 1e-12, "maxiter": 3000})
               for i in np.argsort(vols)[:10]]
    return Rot.from_rotvec(min(results, key=lambda r: r.fun).x).as_matrix()


def cube_symmetries():
    """The 24 proper rotations that permute/flip the coordinate axes."""
    mats = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product([1, -1], repeat=3):
            M = np.zeros((3, 3))
            for r, (c, s) in enumerate(zip(perm, signs)):
                M[r, c] = s
            if np.linalg.det(M) > 0:
                mats.append(M)
    return mats


def rot_angle_deg(R):
    return math.degrees(math.acos(np.clip((np.trace(R) - 1) / 2, -1, 1)))


def parse_extra_rot(spec):
    R = np.eye(3)
    if not spec:
        return R
    for tok in spec.split(","):
        tok = tok.strip().lower()
        axis, deg = tok[0], float(tok[1:])
        if axis not in "xyz":
            raise ValueError(f"bad --extra-rot token {tok!r}; use e.g. x90,z-90")
        R = Rot.from_euler(axis, deg, degrees=True).as_matrix() @ R
    return R


# ------------------------------------------------------------------- SH rotation (deg<=3)
_C1 = 0.4886025119029199
_C2 = [1.0925484305920792, -1.0925484305920792, 0.31539156525252005,
       -1.0925484305920792, 0.5462742152960396]
_C3 = [-0.5900435899266435, 2.890611442640554, -0.4570457994644658, 0.3731763325901154,
       -0.4570457994644658, 1.445305721320277, -0.5900435899266435]


def sh_basis_rest(d, degree):
    """Real SH basis without the DC term, in gsplat/3DGS order and signs. d: [M,3] unit."""
    x, y, z = d[:, 0], d[:, 1], d[:, 2]
    out = []
    if degree >= 1:
        out += [-_C1 * y, _C1 * z, -_C1 * x]
    if degree >= 2:
        xx, yy, zz, xy, yz, xz = x * x, y * y, z * z, x * y, y * z, x * z
        out += [_C2[0] * xy, _C2[1] * yz, _C2[2] * (2 * zz - xx - yy), _C2[3] * xz,
                _C2[4] * (xx - yy)]
    if degree >= 3:
        out += [_C3[0] * y * (3 * xx - yy), _C3[1] * xy * z, _C3[2] * y * (4 * zz - xx - yy),
                _C3[3] * z * (2 * zz - 3 * xx - 3 * yy), _C3[4] * x * (4 * zz - xx - yy),
                _C3[5] * z * (xx - yy), _C3[6] * x * (xx - 3 * yy)]
    return np.stack(out, axis=1)


def rotate_sh_rest(shN, R):
    """Rotate higher-order SH coefficients [N, K, 3] for an object rotated by R."""
    K = shN.shape[1]
    if K == 0:
        return shN
    degree = {3: 1, 8: 2, 15: 3}[K]
    d = Rot.random(4000, random_state=1).apply([0, 0, 1.0])
    A = sh_basis_rest(d, degree)            # Y(d)
    B = sh_basis_rest(d @ R, degree)        # Y(R^T d)   (rows of d @ R are R^T d)
    X, *_ = np.linalg.lstsq(A, B, rcond=None)  # A X = B ;  new coeffs = X @ old
    X = torch.from_numpy(X).to(shN)
    return torch.einsum("kj,njc->nkc", X, shN)


# --------------------------------------------------------------------------- transform
def apply_rigid(splats, R, t):
    out = dict(splats)
    Rt = torch.from_numpy(R).float()
    out["means"] = splats["means"].float() @ Rt.T + torch.from_numpy(t).float()
    q = splats["quats"].double().numpy()
    q = q / (np.linalg.norm(q, axis=1, keepdims=True) + 1e-12)
    q_new = (Rot.from_matrix(R) * Rot.from_quat(q[:, [1, 2, 3, 0]])).as_quat()[:, [3, 0, 1, 2]]
    out["quats"] = torch.from_numpy(q_new).float()
    if "shN" in splats:
        out["shN"] = rotate_sh_rest(splats["shN"].float(), R)
    return out


def robust_box(means, lo=1.0, hi=99.0):
    a, b = np.percentile(means, lo, axis=0), np.percentile(means, hi, axis=0)
    return (a + b) / 2, b - a


# ----------------------------------------------------------------------------- preview
def render_preview(before, after, model, path):
    try:
        import cv2
        sys.path.insert(0, str(REPO / "examples/realsense_tracking/reconstruction"))
        from view_gaussians import render_splats
    except Exception as e:  # noqa: BLE001
        print(f"(skipping preview render: {e})")
        return
    dev = "cuda:0"

    def look_at(eye):
        f = -eye / np.linalg.norm(eye)
        up = np.array([0, 0, 1.0]) if abs(f[2]) < 0.99 else np.array([0, 1.0, 0])
        r = np.cross(f, up); r /= np.linalg.norm(r)
        u = np.cross(r, f)
        c = np.eye(4, dtype=np.float32)
        c[:3, 0], c[:3, 1], c[:3, 2], c[:3, 3] = r, -u, f, eye
        return c

    rows = []
    for label, s in (("input", before), ("aligned", after)):
        s = {k: v.to(dev) for k, v in s.items()}
        sh = int(round(math.sqrt(s["sh0"].shape[1] + s["shN"].shape[1]) - 1))
        _, ext = robust_box(s["means"].cpu().numpy())
        dist = 3.0 * float(np.linalg.norm(ext))
        h = w = 240
        fy = h / (2 * math.tan(math.radians(40) / 2))
        K = torch.tensor([[[fy, 0, w / 2], [0, fy, h / 2], [0, 0, 1]]], device=dev)
        tiles = []
        for name, eye in (("+x", [1, 0, 0]), ("-x", [-1, 0, 0]), ("+y", [0, 1, 0]),
                          ("-y", [0, -1, 0]), ("+z", [0, 0, 1]), ("-z", [0, 0, -1])):
            c2w = torch.from_numpy(look_at(dist * np.array(eye, float))).to(dev)[None]
            with torch.no_grad():
                img = render_splats(model, s, c2w, K, w, h, sh)[0].clamp(0, 1).cpu().numpy()
            t = np.ascontiguousarray((img[..., ::-1] * 255).astype(np.uint8))
            cv2.putText(t, f"{label} {name}", (5, 18), 0, 0.5, (255, 255, 255), 1)
            tiles.append(t)
        rows.append(np.hstack(tiles))
    cv2.imwrite(str(path), np.vstack(rows))
    print(f"Preview: {path}")


# -------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint", help="gaussians.pt from train_gaussians.py")
    ap.add_argument("--model", default="2dgs", choices=["2dgs", "3dgs"])
    ap.add_argument("--method", default="volume", choices=["volume", "normals"],
                    help="volume: tightest bounding box of the gaussian centres, seeded by the "
                         "normal fit (robust to blurry faces); normals: surfel normals only")
    ap.add_argument("--axis-order", default="closest", choices=["closest", "extent"],
                    help="closest: of the 24 cube-equivalent frames, the one nearest the input "
                         "frame; extent: x = longest side, z = shortest")
    ap.add_argument("--extra-rot", default="",
                    help="extra rotation applied last about the aligned axes, e.g. 'x90,z-90'")
    ap.add_argument("--min-opacity", type=float, default=0.3,
                    help="ignore surfels below this opacity when fitting face directions")
    ap.add_argument("--out", default=None, help="output .pt (default: <input>_aligned.pt)")
    ap.add_argument("--no-preview", action="store_true")
    args = ap.parse_args()

    src = Path(args.checkpoint)
    splats = {k: v.detach().cpu() for k, v in torch.load(src, map_location="cpu").items()}
    means = splats["means"].double().numpy()

    normals, w = surfel_normals_and_weights(splats, args.model, args.min_opacity)
    print(f"Fitting box faces from {len(normals)}/{len(means)} surfels (opacity >= {args.min_opacity})")
    R_normals = fit_box_rotation(normals, w)
    R = R_normals
    if args.method == "volume":
        opac = 1.0 / (1.0 + np.exp(-splats["opacities"].double().numpy()))
        pts = means[opac >= args.min_opacity]
        R = fit_min_volume_rotation(pts, [R_normals])
        R = min((S @ R for S in cube_symmetries()), key=lambda M: rot_angle_deg(M @ R_normals.T))
        print(f"Box volume (2-98%): normals fit {robust_volume(R_normals, pts)*1e6:.1f} cm^3 -> "
              f"min-volume fit {robust_volume(R, pts)*1e6:.1f} cm^3 "
              f"({rot_angle_deg(R @ R_normals.T):.1f} deg apart)")

    # choose among the 24 equivalent frames
    if args.axis_order == "closest":
        R = min((S @ R for S in cube_symmetries()), key=rot_angle_deg)
    else:
        rm = means @ R.T
        _, ext = robust_box(rm)
        order = np.argsort(-ext)
        P = np.eye(3)[order]
        if np.linalg.det(P) < 0:
            P[2] *= -1
        R = P @ R
    R = parse_extra_rot(args.extra_rot) @ R

    # recentre on the box centre (robust bbox midpoint in the aligned frame)
    center, ext = robust_box(means @ R.T)
    t = -center
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, t

    # report fit quality: how much surfel area lies on a face direction
    rn = np.abs(normals @ R.T).max(axis=1)
    on_face = float(np.sum(w[rn > math.cos(math.radians(15))]))
    print(f"Rotation from input frame: {rot_angle_deg(R):.1f} deg")
    print(f"Box size (1-99%, cm): x={ext[0]*100:.1f}  y={ext[1]*100:.1f}  z={ext[2]*100:.1f}")
    print(f"Surfel area within 15 deg of a face normal: {on_face*100:.0f}%  "
          f"(reconstruction sharpness, not alignment: low = blurry faces; check the preview)")

    aligned = apply_rigid(splats, R, t)
    out = Path(args.out) if args.out else src.with_name(src.stem + "_aligned.pt")
    torch.save({k: v.contiguous() for k, v in aligned.items()}, out)
    np.save(out.with_name(src.stem + "_box_alignment.npy"), T)
    print(f"Saved {out}\nSaved {out.with_name(src.stem + '_box_alignment.npy')}  (x_aligned = T @ x_input)")

    if not args.no_preview:
        render_preview(splats, aligned, args.model, out.with_name(src.stem + "_aligned_views.png"))


if __name__ == "__main__":
    main()
