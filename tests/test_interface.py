import json
import pickle
import cv2
import numpy as np
import pytest
from src.interface import Observation, score_model, score_models, train_and_evaluate
from src.models import Prediction, PredictionModel, load_model
from src.models.detect import Smooth, find_blobs
from src.scenarios import CONFIGS, SCENARIOS, SETUPS, ScenarioConfig, SensorConfig
from util import observe


@pytest.fixture(scope="module")
def flyby():
    return observe("bird_flyby", 8, **{"visible.drop_prob": .3})


def test_only_bird_scenarios():
    assert SCENARIOS and all(n.startswith("bird_") for n in SCENARIOS)
    assert all([a.name for a in ScenarioConfig.named(n).world().animals] == ["bird"] for n in SCENARIOS)


def test_scenario_uses_the_files_it_is_given(tmp_path):
    w = json.loads((CONFIGS / "waypoints/bird_flyby.json").read_text())
    p = json.loads((CONFIGS / "physics/day.json").read_text())
    w["bird"] = [[t, x, y, z + 3] for t, x, y, z in w["bird"]]
    p["env"]["air_c"], p["bird"]["scale"] = -5, 2.0
    (tmp_path / "w.json").write_text(json.dumps(w))
    (tmp_path / "p.json").write_text(json.dumps(p))
    a, b = ScenarioConfig.named("bird_flyby").world(), ScenarioConfig(tmp_path / "w.json", tmp_path / "p.json").world()
    t = np.array([1.0])
    assert b.animals[0].centre(t)[0, 2] - a.animals[0].centre(t)[0, 2] == pytest.approx(3)
    assert b.env.air_c == -5 and b.animals[0].radii.max() == pytest.approx(2 * a.animals[0].radii.max())


POSE = dict(position=[0, 0, 2], angles=[0, 5, 0])


@pytest.mark.parametrize("bad", [{}, {"a": {"type": "radar", **POSE}}, {"a_b": {"type": "visible", **POSE}},
                                 {"a": {"type": "visible", "fovv": 3, **POSE}}, {"a": {"type": "visible"}},
                                 {"a": {"type": "visible", "offset": [1, 0, 0], **POSE}},
                                 {"a": {"type": "visible", "position": [0, 2], "angles": [0, 5, 0]}},
                                 {"a": {"type": "visible", "position": [0, 0, 2], "angles": [[1, 0, 5, 0], [0, 0, 5, 0]]}}])
def test_bad_sensor_configs_are_refused(bad):
    with pytest.raises((ValueError, KeyError)):
        SensorConfig(bad)


def test_fixed_pose_and_keyframes_are_used_as_given():
    s = ScenarioConfig.named("bird_flyby")
    o = Observation(s, SensorConfig({"fixed": dict(type="thermal", samples=1, position=[3, -4, 6], angles=[20, 10, 0]),
                                     "pan": dict(type="thermal", samples=1, position=[[0, 0, 0, 2], [1, 3, 0, 2]],
                                                 angles=[[0, -30, 0, 0], [1, 30, 0, 0]])}), frames=31)
    for t in (0, 1):
        f = o.obs(t)
        assert np.allclose(f["fixed"].position, [3, -4, 6])
        assert np.degrees(np.arctan2(*f["fixed"].rotation[:2, 2])) == pytest.approx(20, abs=.5)  # sway of ~2 mrad
        o_pan, R_pan = o.cameras["pan"].pose(t)      # frames carry the pose mid-readout, a few ms later
        assert np.allclose(o_pan[0], [3 * t, 0, 2])
        assert np.degrees(np.arctan2(*R_pan[0][:2, 2])) == pytest.approx(60 * t - 30, abs=.5)


def test_every_flight_has_its_sensors():
    for setup in SETUPS:
        for n in SCENARIOS:
            assert SensorConfig.named(setup, n).sensors
    with pytest.raises(ValueError, match="absolute"):
        SensorConfig.named("default", "nowhere")


@pytest.mark.parametrize("name", SCENARIOS)
def test_default_is_one_visible_camera_1_km_away(name):
    s = ScenarioConfig.named(name)
    o = Observation(s)
    assert [c["type"] for c in o.sensors.sensors.values()] == ["visible"]
    t = np.linspace(0, s.duration, 13)
    cam, bird = o.cameras["visible"], s.world().animals[0].centre(t)
    away = np.linalg.norm(bird - cam.pose(t)[0], axis=1)
    assert away[0] == pytest.approx(1000, abs=50)
    if name != "bird_approach":                  # which closes to 500 m
        assert np.allclose(away, 1000, atol=50)
    uv, _ = cam.project(bird, t)
    assert (np.abs(uv - [cam.cx, cam.cy]) < [cam.w * .4, cam.h * .4]).all()


def test_obs_in_any_order_matches_saved_files(flyby, tmp_path):
    late = flyby.obs(flyby.times()[-1])   # renders everything before it
    run = flyby.save(tmp_path / "r", log=None, aux=False)
    dropped = 0
    for i in (5, 0, 7, 3, 1, 2, 4, 6):
        for name, f in flyby.obs(i / flyby.fps).items():
            path = run / "sensor" / name / f"{i:06d}.png"
            assert path.exists() == (f is not None)
            dropped += f is None
            if f is not None:
                assert (cv2.imread(str(path), -1) == f.image).all() and f.index == i
    assert dropped and set(late) == {"visible", "thermal"}


@pytest.mark.parametrize("t", [-.1, 8 / 30, 99])
def test_times_outside_the_flight_are_refused(flyby, t):
    with pytest.raises(ValueError):
        flyby.obs(t)


def test_frames_survive_moving_between_processes():
    o = observe("bird_flyby", 3)
    o.obs(0)                              # half rendered: the copy must start again, not resume wrongly
    copy = pickle.loads(pickle.dumps(o))
    assert (copy.obs(2 / 30)["thermal"].image == o.obs(2 / 30)["thermal"].image).all()


def test_ray_points_at_the_bird(flyby):
    for t in flyby.times():
        for name, f in flyby.obs(t).items():
            if f is None:
                continue
            truth = flyby.truth(t).targets[name]
            to = np.array(truth["position"]) - f.position
            to = to / np.linalg.norm(to)
            # rolling shutter: the pose is for the middle row and the platform shakes, so allow a few mrad
            assert np.linalg.norm(f.ray(*truth["center_px"]) - to) < 5e-3


def test_several_cameras_of_one_type_are_independent():
    cams = {n: dict(type="visible", samples=1, position=[x, 0, 2.5], angles=[0, 3, 0]) for n, x in (("left", -1.5), ("right", 1.5))}
    o = Observation(ScenarioConfig.named("bird_flyby"), SensorConfig(cams), frames=1)
    a, b = o.obs(0)["left"], o.obs(0)["right"]
    assert np.linalg.norm(b.position - a.position) == pytest.approx(3, abs=.01)
    assert (o.obs(0)["left"].image != b.image).any()


def test_training_on_a_test_flight_is_refused():
    c = ScenarioConfig.named
    with pytest.raises(ValueError, match="reuse"):
        train_and_evaluate(["mean"], [c("bird_flyby")], [c("bird_flyby", "dusk")])


def test_custom_model_is_fitted_then_scored(flyby):
    class Oracle(PredictionModel):
        def fit(self, observations):
            assert self.train
            self.n = len(observations)

        def predict(self, obs):
            assert not self.train and set(obs) == {"visible", "thermal"}
            self.i = getattr(self, "i", -1) + 1
            return None if self.i == 0 else Prediction(flyby.truth(self.i / 30).position + [0, 0, .5], np.eye(3))

    row, = score_models([Oracle()], [flyby], [flyby])
    assert row["answered"] == pytest.approx(7 / 8) and row["median_m"] == pytest.approx(.5)
    assert row["median_cross_m"] > row["median_range_m"]
    with pytest.raises(TypeError):
        PredictionModel()


@pytest.mark.parametrize("position,covariance", [
    ([0, 0], np.eye(3)), ([0, 0, np.nan], np.eye(3)), ([0, 0, 0], np.ones(3)), ([0, 0, 0], np.full((3, 3), np.inf)),
    ([0, 0, 0], np.diag([1, 1, -1])), ([0, 0, 0], [[1, .5, 0], [0, 1, 0], [0, 0, 1]])])
def test_invalid_predictions_are_refused(position, covariance):
    with pytest.raises(ValueError):
        Prediction(position, covariance)


def test_a_bare_position_is_refused(flyby):
    class Bare(PredictionModel):
        def predict(self, obs):
            return [0, 0, 0]

    with pytest.raises(TypeError, match="Prediction"):
        score_model(Bare(), flyby)


def test_mean_covariance_is_the_training_spread(flyby):
    model = load_model("mean")()
    model.fit([flyby])
    p = model.predict({})
    miss = np.array([flyby.truth(t).position for t in flyby.times()]) - p.position
    assert np.allclose(p.covariance, miss.T @ miss / len(miss))


def test_detector_covariance_matches_its_filters():
    model = load_model("detect")()
    model.eye = np.array([1., 2, 3])
    model.bearing, model.log_range = Smooth(np.array([0, 1.1, 0]), .002, .3, .3), Smooth(np.log(500), .2, .2, .1)
    p = model._locate()
    assert np.allclose(p.position, [1, 502, 3])
    side = (500 * .002 / 1.1) ** 2
    assert np.allclose(p.covariance, np.diag([side, 100 ** 2, side]))


def test_detector_blobs_include_the_bird(flyby):
    near = []
    for t in flyby.times():
        f = flyby.obs(t)["thermal"]
        if f is not None:
            centres = find_blobs(f)[0]
            near.append(np.hypot(*(centres - flyby.truth(t).targets["thermal"]["center_px"]).T).min() < 6)
    assert sum(near) >= len(near) - 1       # it may miss a frame: the bird crosses warm trees on a busy background


@pytest.mark.parametrize("sensors,cross,limit", [("mono", 1.0, 250), ("stereo", 2.5, 40)])
def test_detector_finds_an_unseen_flight(sensors, cross, limit):
    """Whole flights, sparsely sampled for speed. Stereo measures range; a single viewpoint only infers it from size,
    which at about 600 m is some 30% off: training saw the bird head-on, the test flight sees it from the side.
    Errors in metres are large because the bird is 600 m away; across the line of sight 1 m is under 2 mrad."""
    setup = "stereo" if sensors == "stereo" else "dual"
    seen = []
    for n in ("bird_approach", "bird_climb"):
        cams = SensorConfig.named(setup, n)
        cams = SensorConfig({k: {**v, "samples": 1} for k, v in cams.sensors.items()})
        seen.append(Observation(ScenarioConfig.named(n), cams, fps=5.))
    model = load_model("detect")()
    model.fit(seen[:1])
    r = score_model(model, seen[1])
    assert r["answered"] > .6 and r["median_cross_m"] < cross and r["median_m"] < limit

