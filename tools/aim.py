"""Write src/configs/sensors/<setup>/<flight>.json: each camera follows the bird the way a tracking mount would.

    python tools/aim.py                  # every setup and flight
    python tools/aim.py bird_flyby       # one flight

The fields of view are narrow (src/scenarios.py), so pointing is solved from the flight path rather than written by
hand: each camera aims at where the bird was `LAG` seconds earlier, with keyframes every `STEP` seconds.
"""
import json
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.scenarios import CONFIGS, SCENARIOS, ScenarioConfig  # noqa: E402
from src.world import Path as Track  # noqa: E402

LAG, STEP = .12, .5

# Platform track per flight, [[t, east, north, up], ...]; held before the first and after the last keyframe.
PLATFORM = dict(
    bird_flyby=[[-1, -2, 0, 2.5], [3, 4, .5, 2.5], [8, 11, 1, 2.5]],
    bird_climb=[[-1, 0, 0, 2.2], [12, 1.5, 0, 2.2]],
    bird_approach=[[-2, 0, 0, 2.5], [22, -1.5, .5, 2.5]],
    bird_circle=[[-1, 0, 0, 2.5], [13, 3, 0, 2.5]],
    bird_dive=[[-1, 2, 0, 2.5], [9, -2, .5, 2.5]],
    bird_landing=[[-1, -3, 0, 2.2], [11, 0, 0, 2.2]],
    bird_recede=[[-1, 0, 0, 2.5], [9, 1, 2, 2.5]],
    bird_treeline=[[-1, -4, 0, 2.5], [4, 1, .5, 2.5], [9, 6, 0, 2.5]],
    bird_uturn=[[-1, 0, 0, 2.5], [5, 4, 0, 2.5], [11, 1, 0, 2.5]],
    bird_zigzag=[[-1, 1, 0, 2.2], [13, -1, .5, 2.2]])

# How far south the `default` platform is moved so that the bird is about 1 km away. The approach already starts there.
SETBACK = dict(bird_flyby=260., bird_climb=400., bird_approach=0., bird_circle=260., bird_dive=260., bird_landing=260.,
               bird_recede=260., bird_treeline=260., bird_uturn=260., bird_zigzag=260.)

# Cameras per setup: type and offset east of the platform, metres. Stereo needs a wide base at these ranges.
SETUPS = dict(
    default=dict(visible=("visible", 0.)),
    dual=dict(visible=("visible", 0.), thermal=("thermal", 0.)),
    stereo=dict(left=("visible", -20.), right=("visible", 20.)))


def angles(eye, bird, times):
    """[[t, azimuth, elevation, 0], ...] in degrees from a camera path towards the lagged bird."""
    d = bird(times - LAG) - eye(times)
    az = np.degrees(np.unwrap(np.arctan2(d[:, 0], d[:, 1])))
    el = np.degrees(np.arctan2(d[:, 2], np.hypot(d[:, 0], d[:, 1])))
    return [[round(float(t), 3), round(float(a), 4), round(float(e), 4), 0.0] for t, a, e in zip(times, az, el)]


def write(flight):
    s = ScenarioConfig.named(flight)
    bird = s.world().animals[0].centre
    times = np.arange(-1, s.duration + 1 + 1e-9, STEP)
    for setup, cams in SETUPS.items():
        out, south = {}, SETBACK[flight] if setup == "default" else 0.
        for name, (kind, east) in cams.items():
            pos = [[t, x + east, y - south, z] for t, x, y, z in PLATFORM[flight]]
            out[name] = dict(type=kind, position=pos, angles=angles(Track(pos).pos, bird, times))
        path = CONFIGS / "sensors" / setup / f"{flight}.json"
        path.write_text(json.dumps(out, indent=2) + "\n")
        print(path.relative_to(ROOT))


if __name__ == "__main__":
    for f in sys.argv[1:] or SCENARIOS:
        write(f)

