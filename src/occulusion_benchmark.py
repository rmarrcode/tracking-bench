"""Occlusion benchmark: renders flights under the conditions and artifacts once, then serves them as batches of short clips.

    python -m src.occulusion_benchmark
"""
import hashlib
import json
from pathlib import Path
import cv2
import numpy as np
from .conditions import CONDITIONS, artifacts_for, resolve
from .evaluate import load_truth
from .interface import Observation
from .scenarios import SCENARIOS, ScenarioConfig, SensorConfig
from .sensors import ARTIFACTS

TRAIN_FLIGHTS = tuple(f for f in SCENARIOS if f != "bird_flyby")     # bird_flyby is held out for testing

class DataLoader:
    """Batches of clips (consecutive frames of one flight) from every run saved in the folder `path`.

    Each batch is a dict of arrays, B clips by T frames:
        image            (B, T, H, W, 3) uint8 BGR; all zero where the frame was lost
        delivered        (B, T) bool: False where the frame was lost
        box              (B, T, 4) float32: full extent of the bird [x0, y0, x1, y1] in pixels, given even while it is
                         hidden
        has_box          (B, T) bool: False where the bird is out of view or too small to cover a pixel centre; box is
                         then zero
        visibility       (B, T) float32: fraction of the bird that is not occluded, 0 to 1
        position         (B, T, 3) float32: centre of the bird in the world [east, north, up], metres, given even while
                         it is hidden or the frame was lost. This is the answer: a training target, not a model input
        camera_position  (B, T, 3) float32: the camera in the same world frame, metres
        camera_rotation  (B, T, 3, 3) float32: columns are the camera's right, down and forward axes in the world,
                         so the bird relative to the camera, as [right, down, forward] in metres, is
                         np.einsum("btji,btj->bti", camera_rotation, position - camera_position)

    Clips start every `stride` frames (default: half a clip). Each pass over the loader shuffles them differently.
    """

    def __init__(self, path, batch=4, clip=16, stride=None, shuffle=True, seed=0, sensor="visible"):
        self.batch, self.clip, self.shuffle, self.sensor = batch, clip, shuffle, sensor
        self.rng = np.random.default_rng(seed)
        self.runs = sorted(p.parents[1] for p in Path(path).glob("*/truth/run.json"))
        self.truth = [load_truth(r, sensor) for r in self.runs]
        self.clips = [(k, i) for k, rows in enumerate(self.truth)
                      for i in range(0, len(rows) - clip + 1, stride or max(clip // 2, 1))]
        if not self.clips:
            raise ValueError(f"no clips of {clip} frames in {path}")
        c = json.loads((self.runs[0] / "sensor" / "calibration.json").read_text())[sensor]
        self.shape = c["height"], c["width"], 3

    def __len__(self):
        return -(-len(self.clips) // self.batch)

    def __iter__(self):
        order = self.rng.permutation(len(self.clips)) if self.shuffle else np.arange(len(self.clips))
        for i in range(0, len(order), self.batch):
            clips = [self._load(*self.clips[j]) for j in order[i:i + self.batch]]
            yield {key: np.stack([c[key] for c in clips]) for key in clips[0]}

    def _load(self, run, start):
        rows = self.truth[run][start:start + self.clip]
        birds = [r["targets"][0] for r in rows]
        return dict(
            image=np.stack([self._image(run, r) for r in rows]),
            delivered=np.array([r["delivered"] for r in rows]),
            box=np.array([b["bbox_amodal"] or [0] * 4 for b in birds], np.float32),
            has_box=np.array([b["bbox_amodal"] is not None for b in birds]),
            visibility=np.array([b["visibility"] for b in birds], np.float32),
            position=np.array([b["position"] for b in birds], np.float32),
            camera_position=np.array([r["camera_position"] for r in rows], np.float32),
            camera_rotation=np.array([r["camera_rotation"] for r in rows], np.float32))

    def _image(self, run, row):
        if not row["delivered"]:
            return np.zeros(self.shape, np.uint8)
        file = self.runs[run] / "sensor" / self.sensor / f"{row['frame']:06d}.png"
        image = cv2.imread(str(file))
        if image is None:
            raise FileNotFoundError(file)
        return image


def occulusion_data_cache(conditions, path, artifacts=ARTIFACTS, flights=TRAIN_FLIGHTS, frames=None, **loader_kw):
    """DataLoader over `flights` seen under `conditions` with `artifacts` on. Flights not yet in `path` are rendered
    and saved there, each with a viewer.html."""
    path, conditions = Path(path), resolve(conditions)
    for flight in flights:
        out, partial = path / flight, path / "partial" / flight
        scenario = ScenarioConfig.named(flight)
        o = Observation(scenario, SensorConfig.default(scenario), artifacts, frames=frames, conditions=conditions)
        if out.exists():
            saved = json.loads((out / "truth" / "run.json").read_text())
            if (saved["conditions"], saved["artifacts"], saved["frames"]) != (conditions, sorted(o.artifacts), o.frames):
                raise ValueError(f"{out} was rendered with other conditions, artifacts or frames; "
                                 "delete it or use another path")
        else:
            o.save(partial, aux=False)      # renamed only when complete, so an interrupted render is never reused
            partial.rename(out)
            partial.parent.rmdir()
        if not (out / "viewer.html").exists():
            Observation.write_viewer(out)
    return DataLoader(path, **loader_kw)


if __name__ == "__main__":
    rng = np.random.default_rng(0)      # fixed, so running again draws the same sets and reuses what is rendered
    for i in range(100):
        # each condition and each artifact has a 25 percent chance of being on
        conditions = [name for name in CONDITIONS if rng.random() < .25]
        artifacts = [name for name in ARTIFACTS if rng.random() < .25]
        path = f"occlusion_exp/train/{i}"
        print(f"{i + 1}/100 {path}: {', '.join(conditions) or 'no conditions'}; "
              f"artifacts: {', '.join(artifacts) or 'none'}")
        train = occulusion_data_cache(conditions, path, artifacts)
        print(f"train: {len(train.clips)} clips in {len(train)} batches")
        for key, value in next(iter(train)).items():
            print(f"  {key:17}{value.shape} {value.dtype}")
