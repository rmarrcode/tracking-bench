"""What is simulated (ScenarioConfig) and what watches it (SensorConfig)."""
import copy
import json
import re
from dataclasses import dataclass
from pathlib import Path as FilePath
import numpy as np
from .render import Camera
from .util import rng
from .world import Bird, Path, World

CONFIGS = FilePath(__file__).parent / "configs"
SCENARIOS = tuple(sorted(p.stem for p in (CONFIGS / "waypoints").glob("*.json")))
PHYSICS = tuple(sorted(p.stem for p in (CONFIGS / "physics").glob("*.json")))

# Mounting shared by both cameras. sway_mrad and tones [[Hz, mrad], ...] are platform vibration.
MOUNT = dict(fov=20.0, sway_mrad=2.0, tones=[[17, .7], [31, .4]])

VISIBLE = dict(
    **MOUNT,
    width=480, height=360, pitch_um=6.0, fnum=5.6, k1=-.03, samples=4, readout_ms=16.0,
    bits=12, full_well_e=15000, black_dn=64, qe=[.32, .48, .36], transmission=.88,
    read_noise_e=2.5, adc_noise_e=5.0, row_noise_e=.8, dark_e_per_s=8, prnu=.01, dsnu_e=1.5, col_fpn_e=.7,
    hot_ppm=250, hot_e_per_s=1500, rts_ppm=150,
    max_exposure_ms=16.0, max_gain=24.0, ae_target=.17, ae_speed=.18,
    defocus_px=.45, mech_vignette=.18, veiling_glare=.03, lateral_ca=.0012, dust_spots=3,
    sharpen=.6, jpeg_quality=82, drop_prob=.012)

THERMAL = dict(
    **MOUNT,
    width=160, height=120, pitch_um=12.0, fnum=1.1, k1=-.04, samples=4, readout_ms=12.0,
    netd_k=.05, k_per_count=.02, time_constant_ms=10.0, defocus_px=.35,
    fpn_k=.05, fpn_drift_k_per_s=.006, gain_nonuniformity=.004, dead_ppm=400, dead_offset_k=12.0,
    shading_residual=.1, narcissus_k=.12, housing_c=30.0, housing_drift_k=2.0,
    nuc_interval_s=60.0, nuc_freeze_s=.4, age_since_nuc_s=56.0, agc_min_span_k=4.0, drop_prob=.005)


@dataclass
class Env:
    sun_lux: float = 70000.   # direct, on a surface facing the sun
    sky_lux: float = 14000.
    sun_az: float = 235.
    sun_el: float = 38.
    cloud_transit: float = .0  # depth of passing-cloud dimming
    cloudiness: float = .45
    visibility_m: float = 15000.
    cn2: float = 5e-14         # refractive-index structure constant, m^-2/3
    wind: float = 2.0          # crosswind, m/s
    beta_lwir: float = 2e-4    # LWIR extinction, 1/m
    air_c: float = 16.
    ground_dt: float = 2.
    ground_sd: float = .8
    solar_dt: float = 5.
    sky_c: float = -45.


def flora(seed, focus, clear, trees=26, bushes=22, rocks=12, extra=()):
    """Random vegetation around the focus. `clear(x, y)` marks ground that must stay open."""
    g = rng(seed, "flora")
    out = []

    def place(r0, r1):
        for _ in range(500):
            a, r = g.uniform(0, 2 * np.pi), g.uniform(r0, r1)
            x, y = focus[0] + r * np.sin(a), focus[1] + r * np.cos(a)
            if not clear(x, y):
                return x, y
        raise RuntimeError("no room for vegetation")

    for _ in range(trees):
        tree(out, g, *place(8, 60))
    for _ in range(bushes):
        bush(out, g, *place(5, 45))
    for _ in range(rocks):
        x, y = place(4, 40)
        s = g.uniform(.2, .6)
        out.append(((x, y, s * .3), (s * 1.3, s, s * .7), g.uniform(0, 6), (.27, .25, .23), 1.6, .15))
    for kind, x, y in extra:
        dict(tree=tree, bush=bush)[kind](out, g, x, y)
    for k in range(7):  # distant hills
        x = focus[0] + (k - 3) * 420 + g.uniform(-90, 90)
        out.append(((x, focus[1] + 1300 + g.uniform(0, 300), -30), (420, 260, g.uniform(70, 130)), 0.,
                    (.09, .12, .06), .4, .4))
    return out


def tree(out, g, x, y):
    hgt = g.uniform(5, 9)
    out.append(((x, y, hgt * .3), (.17, .17, hgt * .36), 0., (.13, .10, .07), .6, .3))
    tone = np.array([.07, .12, .035]) * g.uniform(.8, 1.35)
    for _ in range(5):
        r = hgt * g.uniform(.14, .23)
        out.append(((x + g.normal(0, .11) * hgt, y + g.normal(0, .11) * hgt, hgt * g.uniform(.56, .9)),
                    (r, r * g.uniform(.8, 1.1), r * .8), g.uniform(0, 6), tone * g.uniform(.85, 1.15), .5, 1.))


def bush(out, g, x, y):
    s = g.uniform(.5, .85)
    tone = np.array([.10, .14, .045]) * g.uniform(.8, 1.3)
    for _ in range(3):
        out.append(((x + g.normal(0, .35) * s, y + g.normal(0, .35) * s, s * .6), (s * .8, s * .7, s * .8),
                    g.uniform(0, 6), tone, .5, 1.))


class ScenarioConfig:
    """One bird flight: a waypoints file (bird, camera platform, landscape) and a physical constants file."""

    def __init__(self, waypoints_path, physical_constants_path=CONFIGS / "physics" / "day.json", seed=0, env=None):
        self.waypoints_path = FilePath(waypoints_path)
        self.physical_constants_path = FilePath(physical_constants_path)
        self.seed = seed
        self.waypoints = json.loads(self.waypoints_path.read_text())
        physics = json.loads(self.physical_constants_path.read_text())
        env = {**physics["env"], **(env or {})}
        unknown = set(env) - set(Env.__dataclass_fields__)
        if unknown:
            raise KeyError(f"unknown env settings {sorted(unknown)}")
        self.env = Env(**env)
        self.bird = physics["bird"]
        self.name = self.waypoints_path.stem
        if self.physical_constants_path.stem != "day":
            self.name += "_" + self.physical_constants_path.stem
        self.duration = self.waypoints["duration_s"]

    @classmethod
    def named(cls, waypoints, physics="day", **kw):
        """A scenario from src/configs, e.g. named("bird_flyby", "dusk")."""
        return cls(CONFIGS / "waypoints" / f"{waypoints}.json", CONFIGS / "physics" / f"{physics}.json", **kw)

    def world(self):
        w = self.waypoints
        f = dict(w["flora"])
        focus, (x0, x1, y0, y1) = f.pop("focus"), f.pop("clear")
        static = flora(self.seed, focus, lambda x, y: x0 < x < x1 and y0 < y < y1, **f)
        return World(self.seed, self.env, [Bird("bird", w["bird"], **self.bird)], static, w["focus"])

    def describe(self):
        return dict(waypoints=str(self.waypoints_path), physical_constants=str(self.physical_constants_path))


class SensorConfig:
    """Any number of cameras on one platform.

    sensors: {name: {"type": "visible" or "thermal", "offset": [east, north, up] metres, any setting: value}}
    Unlisted settings use VISIBLE or THERMAL above.
    """
    DEFAULTS = dict(visible=VISIBLE, thermal=THERMAL)

    def __init__(self, sensors):
        if not sensors:
            raise ValueError("at least one sensor is needed")
        self.sensors = {}
        for name, given in sensors.items():
            if not re.fullmatch(r"[a-z][a-z0-9]*", name):  # names become file names
                raise ValueError(f"sensor name {name!r} must be lower-case letters and digits")
            given = dict(given)
            kind, offset = given.pop("type"), given.pop("offset", (0, 0, 0))
            if kind not in self.DEFAULTS:
                raise ValueError(f"unknown sensor type {kind!r}; choose from {sorted(self.DEFAULTS)}")
            unknown = set(given) - set(self.DEFAULTS[kind])
            if unknown:
                raise KeyError(f"unknown {kind} settings {sorted(unknown)}")
            self.sensors[name] = dict(type=kind, offset=[float(q) for q in offset],
                                      **copy.deepcopy({**self.DEFAULTS[kind], **given}))

    @classmethod
    def default(cls, names=("visible", "thermal"), overrides=None):
        """One camera per type named. overrides: {"visible": {"samples": 1}, ...}"""
        return cls({n: dict(type=n, **(overrides or {}).get(n, {})) for n in names})

    @classmethod
    def from_file(cls, path):
        return cls(json.loads(FilePath(path).read_text()))

    def camera(self, name, scenario):
        c, w = self.sensors[name], scenario.waypoints
        base = np.array(w["camera"], float)
        base[:, 1:] += c["offset"]
        return Camera(c["width"], c["height"], c["fov"], c["pitch_um"], c["fnum"], c["k1"], Path(base),
                      Path(w["aim"]), dict(sway_mrad=c["sway_mrad"], tones=c["tones"]), scenario.seed)
