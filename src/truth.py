"""Exact ground truth for one rendered frame."""
import numpy as np
from . import render


def bbox(mask):
    """Tight box as [x0, y0, x1, y1] with exclusive upper edges, or None."""
    ys, xs = np.flatnonzero(mask.any(1)), np.flatnonzero(mask.any(0))
    return [int(xs[0]), int(ys[0]), int(xs[-1]) + 1, int(ys[-1]) + 1] if len(xs) else None


def target_truth(sensor, frame, t0):
    """Ground truth for each target, solved at the instant its own image row was exposed."""
    world, cam, g = sensor.world, sensor.cam, frame["truth"]
    ids, out = render.object_ids(world, g), []
    for n, a in enumerate(world.animals, 1):
        row_time = lambda v: t0 + np.asarray(v, float) * sensor.line + (frame["te"] / 2)
        uv, z, t = cam.project_rolling(a.centre, row_time)
        o, _ = cam.pose(t)
        p, v = a.centre(np.array([t]))[0], a.path.vel(np.array([t]))[0]
        los = p - o[0]
        full = render.trace(world, cam, g["t"], only=n)["prim"] >= 0
        vis = ids == n
        box, amodal = bbox(vis), bbox(full)
        d = None
        if frame["disp"] is not None and 0 <= uv[0] < cam.w and 0 <= uv[1] < cam.h:
            d = frame["disp"][int(uv[1]), int(uv[0])].tolist()
        out.append(dict(
            id=n, name=a.name, t=t, position=p.tolist(), velocity=v.tolist(),
            heading_rad=float(np.interp(t, a.path.t, a.path.heading)),
            range_m=float(np.linalg.norm(los)), azimuth_rad=float(np.arctan2(los[0], los[1])),
            elevation_rad=float(np.arctan2(los[2], np.hypot(los[0], los[1]))),
            center_px=uv.tolist() if z > 0 else None, bbox_visible=box, bbox_amodal=amodal,
            visible_px=int(vis.sum()), visibility=float(vis.sum() / max(full.sum(), 1)),
            truncated=bool(amodal and (amodal[0] == 0 or amodal[1] == 0 or amodal[2] == cam.w or amodal[3] == cam.h)),
            shimmer_px=d))
    return out

