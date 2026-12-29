"""Write src/configs/sensors/<setup>/<flight>.json: fixed cameras that hold the whole flight in view.

    python tools/aim.py                  # every setup and flight
    python tools/aim.py bird_flyby       # one flight

The cameras neither move nor turn. The fields of view are narrow (src/scenarios.py), so the direction is solved from
the flight path: each camera points at the middle of the route as it sees it. A route that does not fit in the view of
every camera is refused: bring its waypoints closer together.
"""
import json
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.scenarios import CONFIGS, SCENARIOS, ScenarioConfig, SensorConfig  # noqa: E402

HEIGHT = 2.5        # metres above the ground
MARGIN = 1.2        # metres kept free around the centre of the bird: half its wingspan, and platform vibration

# How far south the `default` camera is moved so that the bird is about 1 km away. The approach already starts there.
SETBACK = dict(bird_flyby=260., bird_climb=400., bird_approach=0., bird_circle=260., bird_dive=260., bird_landing=260.,
               bird_recede=258., bird_treeline=260., bird_uturn=260., bird_zigzag=260.)

# Cameras per setup: type and offset east, metres. Stereo needs a wide base at these ranges, except in the approach: the
# further a camera is to the side, the more a bird coming closer moves across its image.
CLOSER = dict(bird_approach=.5)
SETUPS = dict(
    default=dict(visible=("visible", 0.)),
    dual=dict(visible=("visible", 0.), thermal=("thermal", 0.)),
    stereo=dict(left=("visible", -20.), right=("visible", 20.)))


def middle(eye, route):
    """[azimuth, elevation, 0] in degrees of the middle of the route as seen from eye."""
    d = route - eye
    az = np.degrees(np.unwrap(np.arctan2(d[:, 0], d[:, 1])))
    el = np.degrees(np.arctan2(d[:, 2], np.hypot(d[:, 0], d[:, 1])))
    return [round(float(q.min() + q.max()) / 2, 4) for q in (az, el)] + [0.0]


def in_view(cam, route, times):
    """Whether the bird stays MARGIN metres inside the image at all times."""
    uv, ahead = cam.project(route, times)
    room = np.minimum(uv, [cam.w - 1, cam.h - 1] - uv)
    return bool((ahead > 0).all() and (room > (MARGIN * cam.f / ahead)[:, None]).all())


def write(flight):
    s = ScenarioConfig.named(flight)
    times = np.linspace(0, s.duration, 500)
    route = s.world().animals[0].centre(times)
    for setup, cams in SETUPS.items():
        out, south = {}, SETBACK[flight] if setup == "default" else 0.
        for name, (kind, east) in cams.items():
            eye = [east * CLOSER.get(flight, 1.), -south, HEIGHT]
            out[name] = dict(type=kind, position=eye, angles=middle(eye, route))
        config = SensorConfig(out)
        for name in out:
            if not in_view(config.camera(name, s), route, times):
                raise SystemExit(f"{flight} leaves the view of the {setup} camera {name!r}: bring its waypoints closer "
                                 "together")
        path = CONFIGS / "sensors" / setup / f"{flight}.json"
        path.write_text(json.dumps(out, indent=2) + "\n")
        print(path.relative_to(ROOT))


if __name__ == "__main__":
    for f in sys.argv[1:] or SCENARIOS:
        write(f)
