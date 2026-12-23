"""Writes runs/<name>/images: annotated side-by-side frames and an overview sheet, for people to look at."""
import json
from pathlib import Path
import cv2
import numpy as np
from .evaluate import load_truth

SIZE = (960, 720)
GREEN, ORANGE = (140, 220, 111), (84, 180, 255)


def _panel(run, sensor, rec, est):
    path = run / "sensor" / sensor / f"{rec['frame']:06d}.png"
    img = cv2.imread(str(path)) if rec["delivered"] else None
    if img is None:
        out = np.zeros((SIZE[1], SIZE[0], 3), np.uint8)
        note = "frame dropped"
    else:
        k = SIZE[0] / img.shape[1]
        out = cv2.resize(img, SIZE, interpolation=cv2.INTER_NEAREST)
        for t in rec["targets"]:
            _box(out, t["bbox_visible"], k, GREEN)
        if est:
            _box(out, est["box"], k, ORANGE)
        note = ", ".join(f"{t['name']} {t['range_m']:.0f} m" for t in rec["targets"])
    cv2.rectangle(out, (0, 0), (SIZE[0], 34), (25, 22, 20), -1)
    cv2.putText(out, f"{sensor}  frame {rec['frame']}  {note}", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, .65,
                (230, 230, 230), 1, cv2.LINE_AA)
    return out


def _box(img, b, k, color):
    if b:
        cv2.rectangle(img, (round(b[0] * k), round(b[1] * k)), (round(b[2] * k), round(b[3] * k)), color, 2)


def export_images(run, tracker="ncc", target=0):
    """Green = truth, orange = tracker."""
    run = Path(run)
    sensors = json.load(open(run / "truth" / "run.json"))["sensors"]
    truth = {s: load_truth(run, s) for s in sensors}
    est = {}
    for s in sensors:
        p = run / "results" / f"{s}_{tracker}_{target}.json"
        est[s] = {f["frame"]: f for f in json.load(open(p))["frames"]} if p.exists() else {}
    out = run / "images"
    out.mkdir(exist_ok=True)
    n = len(truth[sensors[0]])
    pick, sheet = set(np.linspace(0, n - 1, min(8, n)).round().astype(int).tolist()), []
    for i in range(n):
        frame = np.hstack([_panel(run, s, truth[s][i], est[s].get(i)) for s in sensors])
        cv2.imwrite(str(out / f"frame_{i:04d}.png"), frame)
        if i in pick:
            sheet.append(cv2.resize(frame, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA))
    if len(sheet) % 2:
        sheet.append(np.zeros_like(sheet[0]))
    cv2.imwrite(str(out / "overview.png"), np.vstack([np.hstack(sheet[j:j + 2]) for j in range(0, len(sheet), 2)]))
    return out
