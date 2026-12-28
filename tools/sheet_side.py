"""From which side is a flattened sheet looked at: from the scroll's centre line or from outside?

    python sheet_side.py MESH.tifxyz UMBILICUS.json

A render of a tifxyz mesh puts mesh column j at image x and mesh row i at image y (x right, y down). Rotating the render by
quarter turns does not change the answer (a rotation keeps handedness); a mirror or a transpose would flip it.
Someone looking at that image stands on the -(dP/dx x dP/dy) side of the surface. This script reports whether that side is the
one facing the scroll's centre line (umbilicus) or the one facing away from it.

It assumes scan coordinates x, y, z in the usual right-handed order and a render that does not mirror the mesh grid. It gives the
dominant orientation of the mesh; it does not find ink.

Why it matters: writing can only be read the right way round from the face it is written on. So if the letters in your render or
label image are NOT mirrored, the written face is the side this script reports. Most sheets are read from the centre side. A sheet
that reads the right way round from OUTSIDE has its writing on the outer face, and tools that assume "the written side faces the
centre" (depth order of surface stacks, mesh-free readers that pick the side with the umbilicus) will read it from the back.

UMBILICUS.json: {"control_points": [{"z": .., "y": .., "x": ..}, ...]} in voxels of the scan the mesh is in.
Needs numpy and tifffile (or pillow).
"""
import argparse, json, os
import numpy as np


def read_tif(path):
    if not os.path.isfile(path): raise SystemExit(f"not found: {path} (a tifxyz mesh is a folder with x.tif, y.tif and z.tif)")
    with open(path, "rb") as f:
        if f.read(7) == b"version": raise SystemExit(f"{path} is a Git LFS pointer, not the image: fetch the real file first (git lfs pull)")
    try:
        import tifffile
    except ImportError:
        tifffile = None
    try:
        if tifffile is not None: return tifffile.imread(path).astype(np.float64)
        from PIL import Image
        Image.MAX_IMAGE_PIXELS = None
        return np.array(Image.open(path)).astype(np.float64)
    except Exception as e:
        raise SystemExit(f"cannot read {path} as a TIFF image: {e}")


def read_umbilicus(path):
    try:
        cp = np.array(sorted((float(c["z"]), float(c["x"]), float(c["y"])) for c in json.load(open(path))["control_points"]))
    except (OSError, ValueError, KeyError, TypeError) as e:
        raise SystemExit(f"cannot read the umbilicus {path}: {e!r}; expected {{\"control_points\": [{{\"z\": .., \"y\": .., \"x\": ..}}, ...]}}")
    if len(cp) < 1: raise SystemExit(f"no control points in {path}")
    return cp


def sheet_side(mesh_dir, umbilicus_json):
    """Returns (mean of n_view . a, share of sampled nodes with a positive value, z range). n_view = normalised dP/dx x dP/dy,
    a = unit vector from the point to the centre line at the same z. Negative mean: looked at from the centre side.
    The mesh is sampled on a coarse grid of nodes; the share is of those nodes, not of surface area."""
    X, Y, Z = (read_tif(os.path.join(mesh_dir, c + ".tif")) for c in "xyz")
    if not (X.ndim == 2 and X.shape == Y.shape == Z.shape): raise SystemExit(f"x.tif, y.tif and z.tif must be 2D images of one size, got {X.shape}, {Y.shape}, {Z.shape}")
    P = np.stack([X, Y, Z], -1); P[~(np.isfinite(P).all(-1) & (P != -1).all(-1) & (Z > 0))] = np.nan       # -1 (or z <= 0) = no point here
    step = max(1, min(P.shape[:2]) // 400); P = P[::step, ::step]                               # a coarse grid is enough for a sign
    with np.errstate(invalid="ignore"):
        n = np.cross(np.gradient(P, axis=1), np.gradient(P, axis=0)); n = n / np.linalg.norm(n, axis=-1, keepdims=True)
    cp = read_umbilicus(umbilicus_json); z0, z1 = np.nanmin(P[..., 2]), np.nanmax(P[..., 2])
    if z0 < cp[0, 0] - 1 or z1 > cp[-1, 0] + 1:
        print(f"note: the mesh spans z {z0:.0f} to {z1:.0f}, the umbilicus only {cp[0, 0]:.0f} to {cp[-1, 0]:.0f}; outside that range its nearest end point is used")
    a = np.stack([np.interp(P[..., 2], cp[:, 0], cp[:, 1]) - P[..., 0], np.interp(P[..., 2], cp[:, 0], cp[:, 2]) - P[..., 1], np.zeros(P.shape[:2])], -1)
    with np.errstate(invalid="ignore"):
        d = (n * a / np.linalg.norm(a, axis=-1, keepdims=True)).sum(-1)
    ok = np.isfinite(d)
    if ok.sum() < 100: raise SystemExit("too few valid mesh nodes with a defined normal: no answer")
    return float(d[ok].mean()), float((d[ok] > 0).mean()), (float(np.nanmin(P[..., 2])), float(np.nanmax(P[..., 2])))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mesh", help="tifxyz folder with x.tif, y.tif, z.tif"); ap.add_argument("umbilicus", help="JSON file with the control points of the centre line")
    a = ap.parse_args(); m, share, (z0, z1) = sheet_side(a.mesh, a.umbilicus)
    side = "from OUTSIDE (the side facing away from the centre line)" if m > 0 else "from the CENTRE side"
    print(f"{os.path.basename(os.path.normpath(a.mesh))}: z {z0:.0f} to {z1:.0f} | the render is looked at {side} | mean {m:+.3f}, {100 * (share if m > 0 else 1 - share):.0f} % of the sampled mesh nodes agree")
    if abs(m) < 0.15: print("  weak: the sheet is nearly edge-on to the centre line here, or the umbilicus is off; check a cross-section")
    print("  if the letters are not mirrored in this render, the written face is that side" + ("; a depth order that ends on the centre side reads it from the back" if m > 0 else ""))
