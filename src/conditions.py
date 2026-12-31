"""Harder viewing conditions, each switched on by name: Observation(..., conditions=["full_occlusion", "noise"]).

They act on the simulated world, light, optics and detector rather than on finished images, so the ground truth
(boxes, visible fraction, camera pose, calibration) stays exact under every one of them.

Artifacts (src/sensors.py) are what a normal camera always does and are on by default. Conditions are extra
difficulty and are off by default; each one switches on the artifacts it works through.
"""
import copy
import dataclasses
import numpy as np
from .util import normalize

CONDITIONS = dict(
    # at: middle of the event as a fraction of the observed time, or a list of them. seconds: how long it lasts,
    # shortened to at most 30% (partial) or 20% (full) of the observed time.
    partial_occlusion=dict(at=.35, seconds=1.5, coverage=.5),   # coverage: average fraction hidden
    full_occlusion=dict(at=.8, seconds=1.0),
    motion_blur=dict(shutter_ms=25.0, vibration=3.0),           # vibration: multiplies the mount's tones
    low_resolution=dict(factor=2.0),                            # same view with this many times fewer pixels across
    noise=dict(gain=24.0, netd_k=.2),                           # visible: least gain; thermal: noise in kelvin
    illumination=dict(depth=.85),                               # share of direct sun lost under passing clouds
    missing=dict(drop_prob=.1, outages_per_s=.8, outage_s=.3))  # single lost frames, and gaps of outage_s on average

NEEDS = dict(motion_blur=("motion_blur", "thermal_lag"), noise=("noise",), illumination=("auto_exposure",),
             missing=("drops",))

GAP = 6.0           # metres from occluder to bird: close, so that every camera of a stereo pair is blocked
BIRD = 1.5          # wingspan at scale 1
DRIFT = 6.0         # m/s at which the stems slide across the line of sight
STEM_SPACING = .5


def resolve(given):
    """Names, or {name: {setting: value}} -> {name: every setting}."""
    given = {given: {}} if isinstance(given, str) else given
    given = given if isinstance(given, dict) else {n: {} for n in given}
    out = {}
    for name, over in given.items():
        if name not in CONDITIONS:
            raise ValueError(f"unknown condition {name!r}; choose from {', '.join(CONDITIONS)}")
        unknown = set(over or {}) - set(CONDITIONS[name])
        if unknown:
            raise ValueError(f"unknown {name} settings {sorted(unknown)}; choose from {sorted(CONDITIONS[name])}")
        out[name] = {**CONDITIONS[name], **(over or {})}
    _check(out)
    return out


def _check(on):
    def need(name, key, ok, what):
        if name in on and not all(ok(v) for v in np.atleast_1d(on[name][key])):
            raise ValueError(f"{name}.{key} must be {what}, got {on[name][key]!r}")

    for n in ("partial_occlusion", "full_occlusion"):
        need(n, "at", lambda v: 0 <= v <= 1, "0 to 1")
        need(n, "seconds", lambda v: v > 0, "above 0")
    need("partial_occlusion", "coverage", lambda v: 0 < v < 1, "between 0 and 1")
    need("motion_blur", "shutter_ms", lambda v: v > 0, "above 0")
    need("motion_blur", "vibration", lambda v: v >= 0, "0 or more")
    need("low_resolution", "factor", lambda v: v >= 1, "1 or more")
    need("noise", "gain", lambda v: v >= 1, "1 or more")
    need("noise", "netd_k", lambda v: v >= 0, "0 or more")
    need("illumination", "depth", lambda v: 0 <= v <= 1, "0 to 1")
    need("missing", "drop_prob", lambda v: 0 <= v <= 1, "0 to 1")
    need("missing", "outages_per_s", lambda v: v >= 0, "0 or more")
    need("missing", "outage_s", lambda v: v > 0, "above 0")


def artifacts_for(on):
    return {a for n in on for a in NEEDS.get(n, ())}


def apply(on, scenario, sensors):
    """Copies of the scenario and sensor configs with everything except the occluders built in."""
    scenario, sensors = copy.copy(scenario), copy.deepcopy(sensors)
    if "illumination" in on:
        depth = max(on["illumination"]["depth"], scenario.env.cloud_transit)
        scenario.env = dataclasses.replace(scenario.env, cloud_transit=depth)
    for c in sensors.sensors.values():
        visible = c["type"] == "visible"
        if "motion_blur" in on:
            q = on["motion_blur"]
            c["tones"] = [[hz, mrad * q["vibration"]] for hz, mrad in c["tones"]]
            c["samples"] = max(c["samples"], 8)     # fewer would show separate ghosts instead of a smear
            if visible:
                c["min_exposure_ms"] = max(c["min_exposure_ms"], q["shutter_ms"])
        if "low_resolution" in on:                  # bigger pixels on the same chip, so the lens is unchanged
            w, k = c["width"], on["low_resolution"]["factor"]
            c["width"], c["height"] = (max(2 * round(n / k / 2), 16) for n in (w, c["height"]))
            k = w / c["width"]
            c["pitch_um"], c["defocus_px"] = c["pitch_um"] * k, c["defocus_px"] / k
        if "noise" in on:
            if visible:
                c["min_gain"] = max(c["min_gain"], on["noise"]["gain"])
            else:
                c["netd_k"] = max(c["netd_k"], on["noise"]["netd_k"])
        if "missing" in on:
            q = on["missing"]
            c["drop_prob"] = max(c["drop_prob"], q["drop_prob"])
            c["outages_per_s"], c["outage_s"] = q["outages_per_s"], q["outage_s"]
    return scenario, sensors


def occluders(on, bird, cameras, seconds):
    """Foliage that slides across the line of sight to the bird. seconds: how long the flight is observed."""
    eye = lambda t: np.mean([c.position.pos(t) for c in cameras], axis=0)
    span, out = BIRD * bird.scale, []
    for name, most in (("partial_occlusion", .3), ("full_occlusion", .2)):
        if name not in on:
            continue
        q = on[name]
        last = min(q["seconds"], most * seconds)
        for at in np.atleast_1d(q["at"]):
            if name == "full_occlusion":            # one bush, wide enough to hide the whole bird for `last`
                r = 2.7 * span
                out.append(Occluder(bird, eye, at * seconds, (2 * r * .98 - span) / last, [0.], (r, 1.5, r)))
            else:                                   # a row of stems with gaps between them
                n = int(np.ceil((DRIFT * last + span) / STEM_SPACING))
                out.append(Occluder(bird, eye, at * seconds, DRIFT, (np.arange(n) - (n - 1) / 2) * STEM_SPACING,
                                    (STEM_SPACING * q["coverage"] / 2, .2, 6.0)))
    return out


class Occluder:
    """Upright ellipsoids side by side, GAP in front of the bird, centred on the line of sight at time `mid`."""

    def __init__(self, bird, eye, mid, speed, offsets, radii):
        self.bird, self.eye, self.mid, self.speed = bird, eye, mid, speed
        self.offsets = np.asarray(offsets, float)
        self.radii = np.tile(np.array(radii, float), (len(self.offsets), 1))

    def pose(self, t):
        """Centres (P, T, 3) and rotations (P, T, 3, 3), as World.pose."""
        to = self.bird.centre(t) - self.eye(t)
        away = np.linalg.norm(to, axis=1, keepdims=True)
        ahead = normalize(to * [1, 1, 0])
        right = np.stack([ahead[:, 1], -ahead[:, 0], 0 * t], -1)
        middle = self.eye(t) + to * (1 - np.minimum(GAP / away, .5))
        side = self.offsets[:, None] + self.speed * (t - self.mid)
        R = np.stack([right, ahead, np.broadcast_to([0., 0, 1], right.shape)], -1)
        return middle + side[..., None] * right, np.broadcast_to(R, (len(self.offsets), *R.shape))

