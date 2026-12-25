import json
import numpy as np
import pytest
from src import render
from src.cli import parse_conditions
from src.conditions import CONDITIONS
from src.interface import Observation
from src.scenarios import SCENARIOS, ScenarioConfig, SensorConfig
from src.truth import bbox
from util import configs


def look(conditions, name="bird_flyby", frames=3, setup="dual", fps=30., **over):
    over = {"visible.samples": 1, "thermal.samples": 1, **over} if setup == "dual" else over
    return Observation(*configs(name, setup, **over), frames=frames, fps=fps, conditions=conditions)


def seen_fraction(o, times):
    """Visible fraction of the bird per camera, from geometry alone (no image is rendered)."""
    out = []
    for t in times:
        for c in o.cameras.values():
            rows = np.full(c.h, t)
            whole = (render.trace(o.world, c, rows, only=1)["prim"] >= 0).sum()
            out.append((render.object_ids(o.world, render.trace(o.world, c, rows)) == 1).sum() / whole)
    return np.array(out)


@pytest.mark.parametrize("setup", ["default", "stereo"])
@pytest.mark.parametrize("name", SCENARIOS)
def test_occlusions_hide_part_then_all_of_the_bird_for_a_while(name, setup):
    o = look(["partial_occlusion", "full_occlusion"], name, None, setup)
    T, plain = o.scenario.duration, look((), name, None, setup)
    part = np.linspace(.35 * T - .7, .35 * T + .7, 12)
    assert .3 < seen_fraction(o, part).mean() / seen_fraction(plain, part).mean() < .7
    assert seen_fraction(o, .8 * T + np.array([-.42, 0, .42])).max() == 0
    around = np.array([0, .8 * T - 1, .8 * T + .9])
    assert np.allclose(seen_fraction(o, around), seen_fraction(plain, around)) and seen_fraction(o, around).min() > .8


def test_truth_and_mask_agree_behind_an_occluder():
    o = look({"partial_occlusion": {"at": .5}}, fps=5., frames=6)
    t = o.times()[3]
    q, mask = o.truth(t).targets["visible"], o.truth(t).masks["visible"]
    assert 0 < q["visibility"] < 1 and mask.sum() == q["visible_px"] and bbox(mask) == q["bbox_visible"]


def test_low_resolution_keeps_the_view_and_scales_the_truth():
    a, b = look((), frames=1), look(["low_resolution"], frames=1)
    for n in ("visible", "thermal"):
        f, g = a.obs(0)[n], b.obs(0)[n]
        assert g.image.shape[:2] == tuple(q // 2 for q in f.image.shape[:2])
        assert g.calibration["fx"] == pytest.approx(f.calibration["fx"] / 2)
        assert b.cameras[n].aperture_m == pytest.approx(a.cameras[n].aperture_m)
        u, v = (np.array(q.truth(0).targets[n]["center_px"]) for q in (a, b))
        assert np.allclose((u + .5) / 2, v + .5, atol=.1)


def test_motion_blur_smears_without_changing_brightness():
    a, b = (look(c, frames=1) for c in ((), ["motion_blur"]))
    f, g = a.obs(0)["visible"], b.obs(0)["visible"]
    assert g.meta["exposure_s"] == pytest.approx(.025) and f.meta["exposure_s"] < .001
    assert g.image.mean() == pytest.approx(f.image.mean(), rel=.05)
    edges = lambda q: np.abs(np.diff(q.image.astype(float), axis=1)).mean()
    assert edges(g) < .8 * edges(f)


def test_noise_grows_without_changing_brightness():
    noise, level = {}, {}
    for c in ((), ("noise",)):
        first = next(look(c, frames=1)._render())
        for n in ("visible", "thermal"):
            a, b = (first[n]["unit"].capture(i, 0.) for i in (1, 2))    # same instant, new noise
            noise[n, len(c)] = (a["raw"].astype(float) - b["raw"]).std()
            level[n, len(c)] = first[n]["capture"]["image"].mean()
    assert noise["visible", 1] > 3 * noise["visible", 0]
    assert noise["thermal", 1] == pytest.approx(4 * noise["thermal", 0], rel=.1)     # .05 K -> .2 K
    assert level["visible", 1] == pytest.approx(level["visible", 0], rel=.05)


def test_illumination_changes_during_the_flight():
    t = np.linspace(0, 6, 100)
    steady, cloudy = (look(c).world.sun_level(t) for c in ((), ["illumination"]))
    assert np.ptp(steady) == 0 and np.ptp(cloudy) > .5


def test_missing_frames_come_in_bursts_and_repeat():
    q = {"missing": {"drop_prob": 0, "outages_per_s": 4, "outage_s": .15}}
    runs = []
    for _ in range(2):
        o = look(q, frames=40, **{"visible.width": 32, "visible.height": 24, "thermal.width": 32, "thermal.height": 24})
        runs.append([o.obs(t)["visible"] is None for t in o.times()])
    assert runs[0] == runs[1] and not runs[0][0] and 5 < sum(runs[0]) < 35
    edges = np.flatnonzero(np.diff([0, *runs[0], 0]))
    assert max(edges[1::2] - edges[::2]) >= 3


def test_all_at_once_leaves_the_given_configs_alone_and_is_recorded(tmp_path):
    s, c = ScenarioConfig.named("bird_flyby"), SensorConfig.named("default", "bird_flyby")
    before = json.dumps(c.sensors), s.env.cloud_transit
    o = Observation(s, c, frames=2, conditions=CONDITIONS)
    run = o.save(tmp_path / "r", log=None, aux=False)
    assert (json.dumps(c.sensors), s.env.cloud_transit) == before
    assert set(json.loads((run / "truth/run.json").read_text())["conditions"]) == set(CONDITIONS)
    assert "full_occlusion" in o.write_viewer(run).read_text()


@pytest.mark.parametrize("bad", ["fog", {"noise": {"level": 3}}, {"full_occlusion": {"seconds": 0}},
                                 {"partial_occlusion": {"coverage": 1}}, {"low_resolution": {"factor": .5}}])
def test_bad_conditions_are_refused(bad):
    with pytest.raises(ValueError):
        look(bad)


def test_command_line_settings_reach_their_condition():
    settings = {"full_occlusion.seconds": 2, "env.cn2": 0}
    assert parse_conditions("full_occlusion,noise", settings) == {"full_occlusion": {"seconds": 2}, "noise": {}}
    assert settings == {"env.cn2": 0}
    with pytest.raises(SystemExit):
        parse_conditions(None, {"noise.gain": 4})

