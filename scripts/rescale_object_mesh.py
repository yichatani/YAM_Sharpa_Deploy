#!/usr/bin/env python
"""
Rescale a reconstructed object model to measured dimensions.

SAM 3D gets the size from one depth view and can be off by several percent (the "block" came out
42.0 x 43.6 x 43.7 mm; the real block is a 38 mm cube). FoundationPose needs the true size: a model
that is too big still fits the faces it sees, and the rest of it (the centre, the hidden faces)
lands in the wrong place.

  python scripts/rescale_object_mesh.py data/objects/block --size-mm 38          # a cube
  python scripts/rescale_object_mesh.py data/objects/block --size-mm 38 40 52    # per model axis

Each model axis is scaled about the model origin so that the axis-aligned extent equals the measured
size. The axes and the origin stay where they are, so poses keep their meaning. This assumes the
measured edges run along the model axes (true for build_object_mesh.py output of a box).

The first run copies mesh/model.obj and mesh/model.ply to model_unscaled.*; every run scales from
those copies, so running it again with new numbers does not compound. Only the vertex coordinates
change (colors and faces are kept). model_cam.ply (capture camera frame) is left as it was.
"""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("object_dir", help="capture folder, e.g. data/objects/block (uses <dir>/mesh)")
    ap.add_argument("--size-mm", type=float, nargs="+", required=True,
                    help="measured size: one value for a cube, or three for the model x, y, z axes")
    args = ap.parse_args()
    if len(args.size_mm) not in (1, 3):
        raise SystemExit("--size-mm takes one value (cube) or three (x y z)")
    target = np.array(args.size_mm * 3 if len(args.size_mm) == 1 else args.size_mm) / 1000.0

    mesh_dir = Path(args.object_dir) / "mesh"
    obj, ply = mesh_dir / "model.obj", mesh_dir / "model.ply"
    obj_src, ply_src = mesh_dir / "model_unscaled.obj", mesh_dir / "model_unscaled.ply"
    if not obj_src.exists():
        shutil.copy2(obj, obj_src)
        print(f"backup {obj} -> {obj_src}")
    if ply.exists() and not ply_src.exists():
        shutil.copy2(ply, ply_src)
        print(f"backup {ply} -> {ply_src}")

    # OBJ: rewrite only the 'v x y z [r g b]' lines, so colors/faces stay byte-identical
    lines = obj_src.read_text().splitlines(keepends=True)
    vidx = [i for i, ln in enumerate(lines) if ln.startswith("v ")]
    verts = np.array([[float(t) for t in lines[i].split()[1:4]] for i in vidx])
    lo, hi = verts.min(0), verts.max(0)
    extents = hi - lo
    scale = target / extents
    print(f"model extents {np.round(extents * 1000, 2)} mm -> {np.round(target * 1000, 2)} mm, "
          f"scale {np.round(scale, 4)}; AABB centre {np.round((lo + hi) / 2 * 1000, 2)} mm (origin kept)")
    for i, v in zip(vidx, verts * scale):
        rest = lines[i].split()[4:]
        lines[i] = "v " + " ".join(f"{c:.8f}" for c in v) + ("" if not rest else " " + " ".join(rest)) + "\n"
    obj.write_text("".join(lines))
    print(f"wrote {obj}")

    if ply_src.exists():
        import trimesh
        m = trimesh.load(ply_src, process=False)
        m.vertices = np.asarray(m.vertices) * scale
        m.export(ply)
        print(f"wrote {ply}")

    info_path = mesh_dir / "info.json"
    info = json.loads(info_path.read_text()) if info_path.exists() else {}
    info["rescale"] = {
        "measured_size_m": target.round(6).tolist(),
        "unscaled_extents_m": extents.round(6).tolist(),
        "scale_xyz": scale.round(6).tolist(),
        "source": obj_src.name,
        "note": "per-axis scale about the model origin; model_cam.ply is not rescaled",
    }
    info["extents_m"] = (extents * scale).round(6).tolist()
    info_path.write_text(json.dumps(info, indent=1))
    print(f"updated {info_path}")


if __name__ == "__main__":
    main()
