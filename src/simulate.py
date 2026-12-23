"""Run a scenario to disk.

runs/<name>/sensor/   what a perception system may see: images, timestamps, exposure metadata, lens calibration
runs/<name>/truth/    everything it may not: poses, boxes, visibility, depth, masks, full configuration
"""
import dataclasses
import json
import shutil
import time
from pathlib import Path
import cv2
import numpy as np
from . import render
from .scenarios import build
from .sensors import ARTIFACTS, SENSORS
from .util import rng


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


def simulate(scenario, out, seed=0, artifacts=ARTIFACTS, sensors=("visible", "thermal"), fps=30.0,
             frames=None, overrides=None, raw=False, aux=True, log=print):
    unknown = set(artifacts) - set(ARTIFACTS)
    if unknown:
        raise ValueError(f"unknown artifacts {sorted(unknown)}; choose from {ARTIFACTS}")
    out = Path(out)
    if out.exists():
        if not (out / "truth" / "run.json").exists() and any(out.iterdir()):
            raise FileExistsError(f"{out} exists and is not a previous run; refusing to overwrite it")
        shutil.rmtree(out)
    (out / "sensor").mkdir(parents=True)
    (out / "truth").mkdir()
    world, cams, duration = build(scenario, seed, overrides)
    total = frames or int(round(duration * fps))
    units, files, calib = {}, {}, {}
    for name in sensors:
        cam, cfg = cams[name]
        units[name] = SENSORS[name](world, cam, cfg, frozenset(artifacts), seed, fps)
        for d in ["sensor/" + name] + (["sensor/" + name + "_raw"] if raw else []) \
                + ([f"truth/{name}_mask", f"truth/{name}_depth"] if aux else []):
            (out / d).mkdir()
        files[name] = (open(out / "sensor" / f"{name}.jsonl", "w"), open(out / "truth" / f"{name}.jsonl", "w"))
        calib[name] = dict(width=cam.w, height=cam.h, fx=cam.f, fy=cam.f, cx=cam.cx, cy=cam.cy,
                           k1=cam.k1 / cam._rn2, distortion="x_d = x_u (1 + k1 r_u^2), normalised coordinates",
                           line_time_s=units[name].line, fps=fps)
    json.dump(calib, open(out / "sensor" / "calibration.json", "w"), indent=1)
    json.dump(dict(scenario=scenario, seed=seed, fps=fps, frames=total, sensors=list(sensors),
                   artifacts=sorted(artifacts), overrides=overrides or {}, env=dataclasses.asdict(world.env),
                   config={k: cams[k][1] for k in sensors}, aux=aux), open(out / "truth" / "run.json", "w"), indent=1)

    start = time.time()
    for i in range(total):
        for name, s in units.items():
            j = rng(seed, name + "/clock", i)
            clocked = "drops" in artifacts
            t0 = i / fps + (j.normal(0, 2e-4) if clocked else 0)
            f = s.capture(i, t0)
            sf, tf = files[name]
            delivered = not (clocked and i > 0 and j.uniform() < s.cfg["drop_prob"])
            fn = f"{i:06d}.png"
            if delivered:  # a dropped frame leaves a gap, exactly as a driver would
                cv2.imwrite(str(out / "sensor" / name / fn), f["image"])
                if raw:
                    cv2.imwrite(str(out / "sensor" / f"{name}_raw" / fn), f["raw"])
                stamp = t0 + (j.normal(0, 1e-4) if clocked else 0)
                sf.write(json.dumps(dict(frame=i, timestamp=round(stamp, 6), file=f"{name}/{fn}", **f["meta"])) + "\n")
            o, R = s.cam.pose(t0 + f["te"] / 2 + s.cam.cy * s.line)
            tf.write(json.dumps(dict(
                frame=i, t0=t0, delivered=delivered, camera_position=o[0].tolist(), camera_rotation=R[0].tolist(),
                targets=target_truth(s, f, t0))) + "\n")
            if aux:
                cv2.imwrite(str(out / "truth" / f"{name}_mask" / fn), render.object_ids(world, f["truth"]))
                cm = render.slant_range(f["truth"]) * 100
                cm = np.where(np.isfinite(cm), np.clip(cm, 1, 65535), 0).astype(np.uint16)
                cv2.imwrite(str(out / "truth" / f"{name}_depth" / fn), cm)
        if log and (i + 1) % 30 == 0:
            log(f"  {scenario}: {i + 1}/{total} frames, {(i + 1) / (time.time() - start):.1f} fps")
    for a, b in files.values():
        a.close(), b.close()
    return out
