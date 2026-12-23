"""Tracker interface and baselines. Trackers receive images only, never the truth directory.

A tracker is any class with
    init(image, box)            box = [x0, y0, x1, y1] on the first frame
    update(image, dt) -> (box or None, score)     None means "target not visible"
"""
import importlib
import json
from pathlib import Path
import cv2
import numpy as np


class SensorStream:
    """Reads only runs/<name>/sensor."""

    def __init__(self, run, sensor):
        self.root = Path(run) / "sensor"
        self.records = [json.loads(x) for x in open(self.root / f"{sensor}.jsonl")]
        self.calibration = json.load(open(self.root / "calibration.json"))[sensor]

    def __iter__(self):
        for r in self.records:
            img = cv2.imread(str(self.root / r["file"]), cv2.IMREAD_UNCHANGED)
            if img is None:
                raise FileNotFoundError(self.root / r["file"])
            yield r, img


class StaticBox:
    """Never moves. The floor any real tracker must beat."""

    def init(self, image, box):
        self.box = list(box)

    def update(self, image, dt):
        return self.box, 1.0


class NCC:
    """Normalised cross-correlation with velocity prediction, scale search and loss detection."""
    accept, learn, rate = .45, .75, .06

    def init(self, image, box):
        g = self._gray(image)
        x0, y0, x1, y1 = box
        self.c = np.array([(x0 + x1) / 2, (y0 + y1) / 2])
        self.size = np.array([max(x1 - x0, 6), max(y1 - y0, 6)], float)
        self.v = np.zeros(2)
        self.lost = 0
        self.t = cv2.getRectSubPix(g, tuple(int(q) for q in self.size), tuple(self.c))
        self.first = self.t.copy()

    @staticmethod
    def _gray(img):
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
        return cv2.GaussianBlur(g.astype(np.float32), (0, 0), .8)

    @staticmethod
    def _local_std(patch, shape):
        h, w = shape
        box = lambda q: cv2.boxFilter(q, cv2.CV_64F, (w, h), anchor=(0, 0), borderType=cv2.BORDER_REFLECT)
        p = patch.astype(np.float64)
        var = box(p * p) - box(p) ** 2
        return np.sqrt(np.maximum(var, 0))[:patch.shape[0] - h + 1, :patch.shape[1] - w + 1]

    def update(self, image, dt):
        g = self._gray(image)
        lim = np.array(g.shape[::-1]) - 1
        pred = np.clip(self.c + self.v * dt, 0, lim)
        half = self.size * (.75 + min(self.lost, 30) * .06) + 8
        win = np.ceil(self.size + 2 * half).astype(int)
        patch = cv2.getRectSubPix(g, tuple(int(q) for q in win), tuple(pred))
        best = (-1, None, 1.0)
        for tmpl in (self.t, self.first):
            for s in (.96, 1.0, 1.04):
                tt = cv2.resize(tmpl, None, fx=s, fy=s)
                if tt.shape[0] > patch.shape[0] or tt.shape[1] > patch.shape[1]:
                    continue
                r = cv2.matchTemplate(patch, tt, cv2.TM_CCOEFF_NORMED)
                # NCC ignores contrast, so faint sky or grass can "match"; discount windows much flatter than the target
                r = r * np.clip(self._local_std(patch, tt.shape) / (.5 * tt.std() + 1e-6), 0, 1)
                _, m, _, loc = cv2.minMaxLoc(r)
                if m > best[0]:
                    at = np.array(loc) + np.array(tt.shape[::-1]) / 2 - .5
                    best = (m, pred - (win - 1) / 2 + at, s)
        score, c, s = best
        if score < self.accept:
            self.lost += 1
            self.c, self.v = pred, self.v * .97
            return None, float(score)
        v = (c - self.c) / max(dt, 1e-3)
        self.v = v if self.lost else .7 * self.v + .3 * v
        self.c, self.lost = c, 0
        self.size = self.size * (1 + .15 * (s - 1))
        if score > self.learn:
            now = cv2.getRectSubPix(g, self.t.shape[::-1], tuple(c))
            self.t = (1 - self.rate) * self.t + self.rate * now
        lo, hi = self.c - (self.size - 1) / 2, self.c + (self.size + 1) / 2
        return [*map(float, lo), *map(float, hi)], float(score)


TRACKERS = {"ncc": NCC, "static": StaticBox}


def load_tracker(spec):
    if spec in TRACKERS:
        return TRACKERS[spec]
    module, _, cls = spec.partition(":")
    if not cls:
        raise ValueError(f"tracker {spec!r} is not one of {sorted(TRACKERS)} or module:Class")
    return getattr(importlib.import_module(module), cls)


def run_tracker(tracker, run, sensor, start_frame, box):
    """One-pass evaluation: initialise once, never re-seed. Returns {frame: (box|None, score)}."""
    out, last = {}, None
    for rec, img in SensorStream(run, sensor):
        if rec["frame"] < start_frame:
            continue
        if last is None:
            if rec["frame"] != start_frame:
                raise ValueError("initial frame was not delivered")
            tracker.init(img, box)
        else:
            out[rec["frame"]] = tracker.update(img, rec["timestamp"] - last)
        last = rec["timestamp"]
    return out
