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
SETUPS = tuple(sorted(p.name for p in (CONFIGS / "sensors").iterdir() if p.is_dir()))

# Mounting shared by both camera types: a long-range camera on a fixed mast. sway_mrad and tones
# [[Hz, mrad], ...] are the residual platform vibration.
MOUNT = dict(sway_mrad=.15, tones=[[17, .05], [31, .03]])

# Telephoto lenses for birds 500 m to 1 km away. The cameras are fixed, so the view has to hold a whole
# flight. At 740 m a 1.5 m bird typically covers about 20 thermal and 65 visible pixels (area of its mask, which swings
# about 2x through a wing beat).
VISIBLE = dict(
    **MOUNT,
    fov=1.7, width=480, height=360, pitch_um=6.0, fnum=5.6, k1=-.03, samples=4, readout_ms=16.0,
    bits=12, full_well_e=15000, black_dn=64, qe=[.32, .48, .36], transmission=.88,
    read_noise_e=2.5, adc_noise_e=5.0, row_noise_e=.8, dark_e_per_s=8, prnu=.01, dsnu_e=1.5, col_fpn_e=.7,
    hot_ppm=250, hot_e_per_s=1500, rts_ppm=150,
    min_exposure_ms=.03, max_exposure_ms=16.0, min_gain=1.0, max_gain=24.0, ae_target=.17, ae_speed=.18,
    defocus_px=.45, mech_vignette=.18, veiling_glare=.03, lateral_ca=.0012, dust_spots=3,
    sharpen=.6, jpeg_quality=82, drop_prob=.012, outages_per_s=0.0, outage_s=.3)

THERMAL = dict(
    **MOUNT,
    fov=1.7, width=272, height=204, pitch_um=12.0, fnum=1.1, k1=-.04, samples=4, readout_ms=12.0,
    netd_k=.05, k_per_count=.02, time_constant_ms=10.0, defocus_px=.35,
    fpn_k=.05, fpn_drift_k_per_s=.006, gain_nonuniformity=.004, dead_ppm=400, dead_offset_k=12.0,
    shading_residual=.1, narcissus_k=.12, housing_c=30.0, housing_drift_k=2.0,
    nuc_interval_s=60.0, nuc_freeze_s=.4, age_since_nuc_s=56.0, agc_min_span_k=4.0, drop_prob=.005,
    outages_per_s=0.0, outage_s=.3)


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
    """One bird flight: a waypoints file (bird path, landscape) and a physical constants file. Cameras are in
    SensorConfig."""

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
        self.flight = self.name = self.waypoints_path.stem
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
    """Any number of cameras, each placed and pointed in world coordinates.

    sensors: {name: {"type": "visible" or "thermal",
                     "position": [east, north, up] metres, or keyframes [[t, east, north, up], ...],
                     "angles": [azimuth, elevation, roll] degrees, or keyframes [[t, azimuth, elevation, roll], ...],
                     any setting: value}}
    Azimuth is clockwise from north, elevation is above the horizontal, roll is clockwise as seen from behind the
    camera. Keyframes are joined by a smooth curve and held before the first and after the last; angles are not
    wrapped, so write 370 rather than 10 to keep turning past north. Unlisted settings use VISIBLE or THERMAL above.

    Positions are absolute, so a set of sensors belongs to one place: src/configs/sensors/<setup>/<flight>.json.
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
            kind = given.pop("type")
            if kind not in self.DEFAULTS:
                raise ValueError(f"unknown sensor type {kind!r}; choose from {sorted(self.DEFAULTS)}")
            pose = {k: _keyframes(name, k, given.pop(k, None)) for k in ("position", "angles")}
            unknown = set(given) - set(self.DEFAULTS[kind])
            if unknown:
                raise KeyError(f"unknown {kind} settings {sorted(unknown)}")
            self.sensors[name] = dict(type=kind, **pose, **copy.deepcopy({**self.DEFAULTS[kind], **given}))

    @classmethod
    def named(cls, setup, flight, overrides=None):
        """Sensors from src/configs/sensors/<setup>/<flight>.json, or from <setup>/<flight>.json if setup is a folder.
        flight: a waypoints name or a ScenarioConfig. overrides: {"visible": {"samples": 1}, ...}"""
        flight = getattr(flight, "flight", flight)
        folder = FilePath(setup) if FilePath(setup).is_dir() else CONFIGS / "sensors" / setup
        path = folder / f"{flight}.json"
        if not path.exists():
            raise ValueError(f"no sensors for {flight!r} in {folder}: sensor positions are absolute, "
                             f"so each flight needs its own file there")
        return cls.from_file(path, overrides)

    @classmethod
    def default(cls, flight, overrides=None):
        """One visible camera about 1 km from the bird, fixed, with the whole flight in view."""
        return cls.named("default", flight, overrides)

    @classmethod
    def from_file(cls, path, overrides=None):
        cams = json.loads(FilePath(path).read_text())
        for name, over in (overrides or {}).items():
            if name not in cams:
                raise KeyError(f"no sensor called {name!r}; choose from {sorted(cams)}")
            cams[name] = {**cams[name], **over}
        return cls(cams)

    def camera(self, name, scenario):
        c = self.sensors[name]
        return Camera(c["width"], c["height"], c["fov"], c["pitch_um"], c["fnum"], c["k1"], Path(c["position"]),
                      Path(c["angles"]), dict(sway_mrad=c["sway_mrad"], tones=c["tones"]), scenario.seed)



def _keyframes(sensor, key, value):
    """A fixed [a, b, c] or keyframes [[t, a, b, c], ...] -> keyframes, times increasing."""
    if value is None:
        raise KeyError(f"sensor {sensor!r} needs {key!r}")
    v = np.asarray(value, float)
    if v.shape == (3,):
        return [[0.0, *v.tolist()], [1.0, *v.tolist()]]
    if v.ndim != 2 or v.shape[1] != 4 or len(v) < 2 or not np.isfinite(v).all() or (np.diff(v[:, 0]) <= 0).any():
        raise ValueError(f"sensor {sensor!r} {key}: give three numbers, or at least two [t, a, b, c] rows "
                         f"with times increasing")
    return v.tolist()
