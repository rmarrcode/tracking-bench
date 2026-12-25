"""The public interface: observe a bird scenario through sensors, and train and test models on it.

ScenarioConfig, SensorConfig   src/scenarios.py
Observation                    here; every saved file, viewer page and image is made through it
PredictionModel                src/models/
train_and_evaluate             here
"""
import dataclasses
import json
import multiprocessing
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
import cv2
import numpy as np
from . import conditions as harder
from . import render
from .export import export_images
from .models import load_model
from .scenarios import ScenarioConfig, SensorConfig
from .sensors import ARTIFACTS, SENSORS
from .truth import target_truth
from .util import rng
from .viewer import write_viewer


@dataclass
class Frame:
    """One image and what the platform knows about it. Holds nothing about the bird."""
    sensor: str
    kind: str                # "visible" (BGR) or "thermal" (grey)
    index: int
    timestamp: float
    image: np.ndarray
    meta: dict               # exposure and gain, or shutter-calibration flag
    calibration: dict
    position: np.ndarray     # camera centre in the world, metres
    rotation: np.ndarray     # columns are camera right, down, forward in the world

    def ray(self, u, v):
        """World unit vector through pixel (u, v), lens distortion removed."""
        c = self.calibration
        xd, yd = (u - c["cx"]) / c["fx"], (v - c["cy"]) / c["fy"]
        x, y = xd, yd
        for _ in range(8):
            q = 1 + c["k1"] * (x * x + y * y)
            x, y = xd / q, yd / q
        d = self.rotation @ np.array([x, y, 1.0])
        return d / np.linalg.norm(d)


@dataclass
class Truth:
    """The answer, for training and scoring only."""
    position: np.ndarray     # bird centre in the world at the requested time, metres
    targets: dict            # {sensor: per-image truth: boxes, visibility, range, ...}
    masks: dict              # {sensor: boolean image of visible bird pixels}


class Observation:
    """A scenario seen through a set of sensors.

    Cameras have memory (exposure, thermal lag, shutter calibration), so frames are always rendered in order;
    asking for a later time renders everything before it, and earlier times come from a cache.
    """

    def __init__(self, scenario_config, sensor_config=None, artifacts=ARTIFACTS, fps=30.0, frames=None,
                 conditions=()):
        """conditions: names from src/conditions.py, or {name: {setting: value}}, e.g. {"full_occlusion": {"seconds": 2}}"""
        unknown = set(artifacts) - set(ARTIFACTS)
        if unknown:
            raise ValueError(f"unknown artifacts {sorted(unknown)}; choose from {ARTIFACTS}")
        self.conditions = harder.resolve(conditions)
        self.scenario, self.sensors = harder.apply(self.conditions, scenario_config,
                                                   sensor_config or SensorConfig.default(scenario_config))
        self.artifacts, self.fps = frozenset(artifacts) | harder.artifacts_for(self.conditions), fps
        longest = int(round(scenario_config.duration * fps))
        self.frames = longest if frames is None else frames
        if not 1 <= self.frames <= longest:
            raise ValueError(f"frames must be 1 to {longest} for {scenario_config.name}")
        self.world = self.scenario.world()
        self.cameras = {n: self.sensors.camera(n, self.scenario) for n in self.sensors.sensors}
        self.world.add_occluders(harder.occluders(self.conditions, self.world.animals[0], list(self.cameras.values()),
                                                  self.frames / fps))
        self.calibration = {n: self._calibration(n) for n in self.cameras}
        self._stream, self._cache = None, []

    def _line(self, name):
        return self.sensors.sensors[name]["readout_ms"] * 1e-3 / self.cameras[name].h \
            if "rolling_shutter" in self.artifacts else 0.0

    def _calibration(self, name):
        c = self.cameras[name]
        return dict(width=c.w, height=c.h, fx=c.f, fy=c.f, cx=c.cx, cy=c.cy, k1=c.k1 / c._rn2,
                    distortion="x_d = x_u (1 + k1 r_u^2), normalised coordinates",
                    line_time_s=self._line(name), fps=self.fps)

    def times(self):
        return np.arange(self.frames) / self.fps

    def obs(self, t):
        """Observations from all sensors at time t: {sensor: Frame, or None if that frame was dropped}."""
        return self._at(t)[0]

    def truth(self, t):
        return self._at(t)[1]

    def _at(self, t):
        i = int(round(t * self.fps))
        if not 0 <= i < self.frames:
            raise ValueError(f"t={t} is outside 0 to {(self.frames - 1) / self.fps:.3f} s")
        while len(self._cache) <= i:
            if self._stream is None:
                self._stream, self._cache = self._render(), []
            k = len(self._cache)
            seen, targets, masks = {}, {}, {}
            for n, r in next(self._stream).items():
                f = r["capture"]
                seen[n] = Frame(n, self.sensors.sensors[n]["type"], k, r["stamp"], f["image"], f["meta"],
                                self.calibration[n], r["position"], r["rotation"]) if r["delivered"] else None
                targets[n] = target_truth(r["unit"], f, r["t0"])[0]
                masks[n] = render.object_ids(self.world, f["truth"]) == 1
            where = self.world.animals[0].centre(np.array([k / self.fps]))[0]
            self._cache.append((seen, Truth(where, targets, masks)))
        return self._cache[i]

    def __getstate__(self):  # a half-finished render cannot move between processes; finished frames can
        return {**self.__dict__, "_stream": None}

    def _render(self):
        """Yields {sensor: record} per frame, starting from factory-fresh sensors each time it is called."""
        seed, clocked = self.scenario.seed, "drops" in self.artifacts
        units = {n: SENSORS[c["type"]](self.world, self.cameras[n], c, self.artifacts, seed, self.fps, n)
                 for n, c in self.sensors.sensors.items()}
        back = dict.fromkeys(units, 0.0)  # when the current outage of each sensor ends
        for i in range(self.frames):
            out = {}
            for name, s in units.items():
                j = rng(seed, name + "/clock", i)
                t0 = i / self.fps + (j.normal(0, 2e-4) if clocked else 0)
                f = s.capture(i, t0)
                delivered = not (clocked and i > 0 and j.uniform() < s.cfg["drop_prob"])
                if clocked and i > 0 and s.cfg["outages_per_s"] > 0:
                    q = rng(seed, name + "/outage", i)
                    if i / self.fps >= back[name] and q.uniform() < s.cfg["outages_per_s"] / self.fps:
                        back[name] = i / self.fps + s.cfg["outage_s"] * q.uniform(.5, 1.5)
                    delivered = delivered and i / self.fps >= back[name]
                stamp = t0 + (j.normal(0, 1e-4) if clocked and delivered else 0)
                o, R = s.cam.pose(t0 + f["te"] / 2 + s.cam.cy * s.line)
                out[name] = dict(unit=s, capture=f, t0=t0, delivered=delivered, stamp=round(stamp, 6),
                                 position=o[0], rotation=R[0])
            yield out

    # ---- everything written to disk ----------------------------------------------------------

    def save(self, out, raw=False, aux=True, log=print):
        """Write the whole run.

        <out>/sensor/   what a perception system may see: images, timestamps, exposure metadata, calibration
        <out>/truth/    everything it may not: poses, boxes, visibility, depth, masks, full configuration
        """
        out = Path(out)
        if out.exists():
            if not (out / "truth" / "run.json").exists() and any(out.iterdir()):
                raise FileExistsError(f"{out} exists and is not a previous run; refusing to overwrite it")
            shutil.rmtree(out)
        names = list(self.cameras)
        for n in names:
            for d in [f"sensor/{n}"] + ([f"sensor/{n}_raw"] if raw else []) \
                    + ([f"truth/{n}_mask", f"truth/{n}_depth"] if aux else []):
                (out / d).mkdir(parents=True)
        (out / "truth").mkdir(exist_ok=True)
        (out / "sensor" / "calibration.json").write_text(json.dumps(self.calibration, indent=1))
        (out / "truth" / "run.json").write_text(json.dumps(dict(
            scenario=self.scenario.name, **self.scenario.describe(), seed=self.scenario.seed, fps=self.fps,
            frames=self.frames, sensors=names, artifacts=sorted(self.artifacts),
            conditions=self.conditions,
            env=dataclasses.asdict(self.scenario.env), bird=self.scenario.bird,
            config=self.sensors.sensors, aux=aux), indent=1))
        lines = {n: ([], []) for n in names}
        start = time.time()
        for i, records in enumerate(self._render()):
            fn = f"{i:06d}.png"
            for n, r in records.items():
                f = r["capture"]
                if r["delivered"]:  # a dropped frame leaves a gap, exactly as a driver would
                    cv2.imwrite(str(out / "sensor" / n / fn), f["image"])
                    if raw:
                        cv2.imwrite(str(out / "sensor" / f"{n}_raw" / fn), f["raw"])
                    lines[n][0].append(json.dumps(dict(frame=i, timestamp=r["stamp"], file=f"{n}/{fn}", **f["meta"])))
                lines[n][1].append(json.dumps(dict(
                    frame=i, t0=r["t0"], delivered=r["delivered"], camera_position=r["position"].tolist(),
                    camera_rotation=r["rotation"].tolist(), targets=target_truth(r["unit"], f, r["t0"]))))
                if aux:
                    cv2.imwrite(str(out / "truth" / f"{n}_mask" / fn), render.object_ids(self.world, f["truth"]))
                    dm = render.slant_range(f["truth"]) * 10  # decimetres: targets are 500 m to 1 km away
                    dm = np.where(np.isfinite(dm), np.clip(dm, 1, 65535), 0).astype(np.uint16)
                    cv2.imwrite(str(out / "truth" / f"{n}_depth" / fn), dm)
            if log and (i + 1) % 30 == 0:
                log(f"  {self.scenario.name}: {i + 1}/{self.frames} frames, {(i + 1) / (time.time() - start):.1f} fps")
        for n in names:
            for d, rows in zip(("sensor", "truth"), lines[n]):
                (out / d / f"{n}.jsonl").write_text("".join(x + "\n" for x in rows))
        return out

    # These work on any saved run, so they need no scenario.
    write_viewer = staticmethod(write_viewer)
    export_images = staticmethod(export_images)


# ---- train on some scenarios, test on others -------------------------------------------------

def train_and_evaluate(models, train, test, sensors="default", workers=1, **observation_kw):
    """Fit each model on the `train` ScenarioConfigs, score it on the `test` ones. Returns a list of result dicts.

    models: names from models.MODELS, "module:Class", or PredictionModel instances.
    sensors: a setup name such as "stereo" (each flight gets its own file, since sensor positions are absolute),
        a folder of <flight>.json files, {flight: SensorConfig}, or one SensorConfig used for every flight.
    workers: scenarios rendered at once, in separate processes.
    Refuses a test flight path that was also trained on, even under other physics: a model could memorise it.
    """
    if not train or not test:
        raise ValueError("need at least one training and one test scenario")
    flown = [c.waypoints["bird"] for c in train]
    shared = sorted({c.name for c in test if c.waypoints["bird"] in flown})
    if shared:
        raise ValueError(f"test scenarios reuse a training flight path: {shared}")
    def pick(c):
        if isinstance(sensors, SensorConfig):
            return sensors
        return sensors[c.flight] if isinstance(sensors, dict) else SensorConfig.named(sensors, c)

    seen = [Observation(c, pick(c), **observation_kw) for c in [*train, *test]]
    if workers > 1:
        with ProcessPoolExecutor(workers, multiprocessing.get_context("spawn"), initializer=cv2.setNumThreads,
                                 initargs=(1,)) as ex:
            seen = list(ex.map(_rendered, seen))
    return score_models(models, seen[:len(train)], seen[len(train):])


def _rendered(observation):
    observation.obs(observation.times()[-1])
    return observation


def score_models(models, train, test):
    """As train_and_evaluate, on Observations that already exist (so their frames are rendered only once)."""
    rows = []
    for spec in models:
        model = load_model(spec)() if isinstance(spec, str) else spec
        model.train = True
        model.fit(train)
        model.train = False
        rows += [dict(model=spec if isinstance(spec, str) else type(spec).__name__, scenario=o.scenario.name,
                      train=[q.scenario.name for q in train], **score_model(model, o)) for o in test]
    return rows


def score_model(model, observation):
    """Median 3D error over all frames, split into error along the line of sight and across it."""
    model.reset()
    errs, along, across = [], [], []
    for t in observation.times():
        guess = model.predict(observation.obs(t))
        if guess is None:
            continue
        truth = observation.truth(t)
        guess = np.asarray(guess, float)
        if guess.shape != (3,) or not np.isfinite(guess).all():
            raise ValueError(f"predict must return three finite numbers or None, got {guess!r}")
        eye = next(iter(observation.cameras.values())).pose(t)[0][0]
        los = truth.position - eye
        miss, los = guess - truth.position, los / np.linalg.norm(los)
        errs.append(float(np.linalg.norm(miss)))
        along.append(abs(float(miss @ los)))
        across.append(float(np.linalg.norm(miss - (miss @ los) * los)))
    mid = lambda q: float(np.median(q)) if q else None
    return dict(frames=observation.frames, answered=len(errs) / observation.frames, median_m=mid(errs),
                p90_m=float(np.percentile(errs, 90)) if errs else None, median_range_m=mid(along),
                median_cross_m=mid(across))
