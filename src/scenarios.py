"""Scenario library. A scenario is an environment, targets, a camera platform and sensor overrides."""
import copy
from dataclasses import dataclass
import numpy as np
from .render import Camera
from .util import rng
from .world import Bird, Path, Quadruped, World

VISIBLE = dict(
    width=480, height=360, pitch_um=6.0, fnum=4.0, k1=-.03, samples=4, readout_ms=16.0,
    bits=12, full_well_e=15000, black_dn=64, qe=[.32, .48, .36], transmission=.88,
    read_noise_e=2.5, adc_noise_e=5.0, row_noise_e=.8, dark_e_per_s=8, prnu=.01, dsnu_e=1.5, col_fpn_e=.7,
    hot_ppm=250, hot_e_per_s=1500, rts_ppm=150,
    max_exposure_ms=16.0, max_gain=24.0, ae_target=.17, ae_speed=.18,
    defocus_px=.45, mech_vignette=.18, veiling_glare=.03, lateral_ca=.0012, dust_spots=3,
    sharpen=.6, jpeg_quality=82, drop_prob=.012)

THERMAL = dict(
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


def _corridor(x0, x1, y0, y1):
    return lambda x, y: x0 < x < x1 and y0 < y < y1


def meadow_deer(seed):
    deer = Quadruped("deer", [(-1, -10.5, 57, 0), (1, -7.2, 58, 0), (4, -1.6, 60, 0), (6, 1.6, 60.5, 0), (9, 7, 59, 0), (11, 10, 58, 0)])
    extra = [("tree", -3.6, 51), ("bush", 1.4, 54), ("bush", 2.9, 54.5), ("tree", 13, 72)]
    return dict(
        env=Env(cloud_transit=.55), duration=8.0, animals=[deer], focus=(0, 60),
        static=flora(seed, (0, 60), _corridor(-12, 12, -10, 66), extra=extra),
        base=[(-1, 0, 0, 2.2), (20, 0, 0, 2.2)],
        aim=[(-1, -8.5, 59, .9), (1, -7, 59, .9), (4, -2.4, 60, 1), (6, .8, 60, 1), (9, 6, 60, .9), (11, 9, 60, .9)],
        shake=dict(sway_mrad=.5, tones=[]), fov=12.0, visible={}, thermal={})


def heat_haze(seed):
    deer = Quadruped("deer", [(-1, -5, 398, 0), (2, -2.5, 400, 0), (4, -1.2, 401, 0), (5.5, -1.0, 401, 0), (9, 4, 400, 0), (11, 7, 399, 0)])
    return dict(
        env=Env(sun_el=62, sun_lux=95000, sky_lux=16000, cn2=8e-13, wind=1.5, visibility_m=9000, air_c=31,
                ground_dt=11, ground_sd=2.0, solar_dt=9, sky_c=-25),
        duration=8.0, animals=[deer], focus=(0, 400),
        static=flora(seed, (0, 400), _corridor(-9, 9, -10, 408), trees=14, bushes=24, extra=[("bush", 1.4, 392)]),
        base=[(-1, 0, 0, 4), (20, 0, 0, 4)],
        aim=[(-1, -3, 400, 1), (2, -2, 400, 1), (5.5, -.3, 400, 1), (9, 3, 400, 1), (11, 5, 400, 1)],
        shake=dict(sway_mrad=.12, tones=[(11, .02)]), fov=2.5, visible={}, thermal={})


def dusk_foxes(seed):
    red = (.30, .15, .07)
    a = Quadruped("fox_a", [(-1, -4.6, 34, 0), (2, -2, 35, 0), (4, 0, 35, 0), (6, 1.8, 34.6, 0), (9, 4.6, 35, 0), (11, 7, 36, 0)], .45, red, .5)
    b = Quadruped("fox_b", [(-1, 5, 37, 0), (2, 2.4, 36.6, 0), (4, .1, 36.4, 0), (6, -2, 36.8, 0), (9, -5, 37, 0), (11, -7, 37, 0)], .43, red, .5)
    return dict(
        env=Env(sun_lux=0., sky_lux=3.0, sun_el=20, air_c=8, ground_dt=1.0, ground_sd=.6, solar_dt=1.0, sky_c=-40),
        duration=8.0, animals=[a, b], focus=(0, 35),
        static=flora(seed, (0, 35), _corridor(-8, 8, -10, 41), extra=[("bush", 3.2, 31.5)]),
        base=[(-1, 0, 0, 2), (20, 0, 0, 2)],
        aim=[(-1, -1.5, 35, .4), (4, 0, 35, .4), (9, 1.2, 35, .4), (11, 1.4, 35, .4)],
        shake=dict(sway_mrad=.5, tones=[]), fov=12.0, visible=dict(fnum=2.0), thermal={})


def bird_flyby(seed):
    bird = Bird("bird", [(-1, -44, 46, 9), (1, -22, 42, 7), (3, 0, 40, 5.5), (5, 21, 43, 7.5), (7, 40, 50, 10)],
                albedo=(.20, .16, .12), warmth=.35)
    return dict(
        env=Env(cloudiness=.7), duration=6.0, animals=[bird], focus=(0, 55),
        static=flora(seed, (0, 62), _corridor(-60, 60, -10, 54), trees=34, extra=[("tree", 5, 34)]),
        base=[(-1, -2, 0, 2.5), (3, 4, .5, 2.5), (8, 11, 1, 2.5)],
        aim=[(-1, -41, 45, 6.8), (1, -21, 43, 5.5), (3, -1.5, 42, 4.5), (5, 19, 43, 5.8), (7, 38, 49, 8)],
        shake=dict(sway_mrad=2.0, tones=[(17, .7), (31, .4)]), fov=20.0, visible=dict(fnum=5.6), thermal={})


SCENARIOS = {f.__name__: f for f in (meadow_deer, heat_haze, dusk_foxes, bird_flyby)}


def build(name, seed, overrides=None):
    """Returns world, {sensor: (camera, config)}, duration. overrides: {'thermal.netd_k': value, 'env.cn2': ...}"""
    s = SCENARIOS[name](seed)
    cfgs = dict(visible={**copy.deepcopy(VISIBLE), **s["visible"]}, thermal={**copy.deepcopy(THERMAL), **s["thermal"]})
    for key, val in (overrides or {}).items():
        group, _, field = key.partition(".")
        if group == "env" and hasattr(s["env"], field):
            setattr(s["env"], field, val)
        elif group in cfgs and field in cfgs[group]:
            cfgs[group][field] = val
        else:
            raise KeyError(f"unknown setting {key!r}")
    world = World(seed, s["env"], s["animals"], s["static"], s["focus"])
    base, aim = Path(s["base"]), Path(s["aim"])
    cams = {k: (Camera(c["width"], c["height"], s["fov"], c["pitch_um"], c["fnum"], c["k1"], base, aim, s["shake"],
                       seed), c) for k, c in cfgs.items()}
    return world, cams, s["duration"]
