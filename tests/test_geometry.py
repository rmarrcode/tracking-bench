import numpy as np
import pytest
from src import render
from src.render import Camera
from src.scenarios import SCENARIOS, SETUPS, ScenarioConfig, SensorConfig
from src.world import Path
from util import build


def cam(angles, fov=20.0, k1=-.05, shake=None):
    """Camera at (0, 0, 2); angles: [(t, azimuth, elevation, roll) degrees, ...]"""
    base = Path([(-1, 0, 0, 2), (20, 0, 0, 2)])
    return Camera(320, 240, fov, 6, 4, k1, base, Path(angles), shake or dict(sway_mrad=0, tones=[]), 0)


def test_projection_inverts_rays_including_distortion():
    c = cam([(-1, 10, 5, 3), (20, 10, 5, 3)])
    o, R = c.pose(0.)
    for v, u in ((0, 0), (17, 300), (120, 160), (239, 319)):
        P = o[0] + 37 * R[0] @ c.rays[v, u]
        uv, z = c.project(P[None], np.zeros(1))
        assert np.allclose(uv[0], (u, v), atol=1e-3) and z[0] == pytest.approx(37)


@pytest.mark.parametrize("name", SCENARIOS)
def test_truth_centre_lands_on_the_target_at_the_right_depth(name):
    w, cams, _ = build(name)
    c, cfg = cams["visible"]
    line, t0 = cfg["readout_ms"] * 1e-3 / c.h, 1.0
    a = w.animals[0]
    uv, z, t = c.project_rolling(a.centre, lambda v: t0 + np.asarray(v, float) * line)
    g = render.trace(w, c, t0 + np.arange(c.h) * line, only=1)
    u, v = np.rint(uv).astype(int)
    assert g["prim"][v, u] >= 0
    assert abs(g["depth"][v, u] - z) < 0.6 * a.scale
    assert abs(t - (t0 + v * line)) < 2 * line


def test_rolling_shutter_shear_matches_pan_rate():
    """A pole seen by a panning camera leans by pan rate x readout time."""
    w, _, _ = build("bird_climb")
    pan = 6.0                                 # degrees per second, passing north at t = 1
    c = cam([(0, -pan, 0, 0), (1, 0, 0, 0), (2, pan, 0, 0)], k1=0)
    line = 60e-6
    pole = lambda h: (lambda t: np.tile([0., 50, h], (len(np.atleast_1d(t)), 1)))
    lean = {}
    for ln in (0, line):
        top, bot = (c.project_rolling(pole(h), lambda v: 1.0 + (np.asarray(v, float) - 120) * ln)[0] for h in (6, -2))
        lean[ln] = (bot - top)
    rows = lean[line][1]
    rate = np.radians(pan) * c.f              # px/s at the image centre
    assert lean[line][0] - lean[0][0] == pytest.approx(-rate * rows * line, rel=.05)


@pytest.mark.parametrize("az,el,roll", [(0, 0, 0), (90, 0, 0), (30, 20, 0), (0, 0, 30), (-120, -10, 45)])
def test_angles_point_the_camera(az, el, roll):
    c = cam([(-1, az, el, roll), (20, az, el, roll)], k1=0)
    o, R = c.pose(0.)
    a, e, r = np.radians([az, el, roll])
    fwd = [np.sin(a) * np.cos(e), np.cos(a) * np.cos(e), np.sin(e)]
    assert np.allclose(o[0], [0, 0, 2]) and np.allclose(R[0][:, 2], fwd)
    level_right = np.array([np.cos(a), -np.sin(a), 0])
    assert R[0][:, 0] @ level_right == pytest.approx(np.cos(r))
    assert R[0][2, 0] == pytest.approx(-np.sin(r) * np.cos(e))     # rolled clockwise, the right side dips


def test_visibility_fraction_never_exceeds_one_and_occlusion_happens():
    w, cams, _ = build("bird_flyby")
    c = cams["thermal"][0]
    seen = []
    for t in np.arange(3, 4, .125):
        rows = np.full(c.h, t)
        vis = render.object_ids(w, render.trace(w, c, rows)) == 1
        full = render.trace(w, c, rows, only=1)["prim"] >= 0
        assert not (vis & ~full).any()
        seen.append(vis.sum() / full.sum())
    assert min(seen) < .1 and max(seen) > .9


@pytest.mark.parametrize("setup", SETUPS)
@pytest.mark.parametrize("name", SCENARIOS)
def test_cameras_stay_fixed_and_hold_the_whole_flight(name, setup):
    s, cams = ScenarioConfig.named(name), SensorConfig.named(setup, name)
    t = np.linspace(0, s.duration, 300)
    bird = s.world().animals[0].centre(t)
    for n in cams.sensors:
        c = cams.camera(n, s)
        assert max(np.ptp(q.pos(t), axis=0).max() for q in (c.position, c.angles)) < 1e-9
        uv, ahead = c.project(bird, t)
        room = np.minimum(uv, [c.w - 1, c.h - 1] - uv).min(1)
        assert (room > .75 * c.f / ahead).all()         # half a wingspan, so the wings are in view as well
