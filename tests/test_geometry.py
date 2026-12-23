import numpy as np
import pytest
from p1sim import render
from p1sim.render import Camera
from p1sim.scenarios import SCENARIOS, build
from p1sim.world import Path


def cam(aim, fov=20.0, k1=-.05, shake=None):
    base = Path([(-1, 0, 0, 2), (20, 0, 0, 2)])
    return Camera(320, 240, fov, 6, 4, k1, base, Path(aim), shake or dict(sway_mrad=0, tones=[]), 0)


def test_projection_inverts_rays_including_distortion():
    c = cam([(-1, 0, 50, 2), (20, 0, 50, 2)])
    o, R = c.pose(0.)
    for v, u in ((0, 0), (17, 300), (120, 160), (239, 319)):
        P = o[0] + 37 * R[0] @ c.rays[v, u]
        uv, z = c.project(P[None], np.zeros(1))
        assert np.allclose(uv[0], (u, v), atol=1e-3) and z[0] == pytest.approx(37)


@pytest.mark.parametrize("name", SCENARIOS)
def test_truth_centre_lands_on_the_target_at_the_right_depth(name):
    w, cams, _ = build(name, 0)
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
    w, _, _ = build("meadow_deer", 0)
    c = cam([(0, -5, 50, 2), (1, 5, 50, 2), (2, 15, 50, 2)], k1=0)
    line = 60e-6
    pole = lambda h: (lambda t: np.tile([0., 50, h], (len(np.atleast_1d(t)), 1)))
    lean = {}
    for ln in (0, line):
        top, bot = (c.project_rolling(pole(h), lambda v: 1.0 + (np.asarray(v, float) - 120) * ln)[0] for h in (6, -2))
        lean[ln] = (bot - top)
    rows = lean[line][1]
    o, d1 = c.base.pos(1.0), c.aim.vel(1.0)
    rate = d1[0] / 50 * np.cos(np.arctan2(c.aim.pos(1.0)[0], 50)) ** 2 * c.f   # px/s
    assert lean[line][0] - lean[0][0] == pytest.approx(-rate * rows * line, rel=.05)


def test_visibility_fraction_never_exceeds_one_and_occlusion_happens():
    w, cams, _ = build("bird_flyby", 0)
    c = cams["thermal"][0]
    seen = []
    for t in np.arange(3, 4, .125):
        rows = np.full(c.h, t)
        vis = render.object_ids(w, render.trace(w, c, rows)) == 1
        full = render.trace(w, c, rows, only=1)["prim"] >= 0
        assert not (vis & ~full).any()
        seen.append(vis.sum() / full.sum())
    assert min(seen) < .1 and max(seen) > .9
