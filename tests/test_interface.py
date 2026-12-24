import json
import pickle
import cv2
import numpy as np
import pytest
from src.interface import Observation, score_model, score_models, train_and_evaluate
from src.models import PredictionModel, load_model
from src.models.detect import find_blobs
from src.scenarios import CONFIGS, SCENARIOS, ScenarioConfig, SensorConfig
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


@pytest.mark.parametrize("bad", [{}, {"a": {"type": "radar"}}, {"a_b": {"type": "visible"}}, {"a": {"type": "visible", "fovv": 3}}])
def test_bad_sensor_configs_are_refused(bad):
    with pytest.raises((ValueError, KeyError)):
        SensorConfig(bad)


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
    cams = {n: dict(type="visible", samples=1, offset=[x, 0, 0]) for n, x in (("left", -1.5), ("right", 1.5))}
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
            return None if self.i == 0 else flyby.truth(self.i / 30).position + [0, 0, .5]

    row, = score_models([Oracle()], [flyby], [flyby])
    assert row["answered"] == pytest.approx(7 / 8) and row["median_m"] == pytest.approx(.5)
    assert row["median_cross_m"] > row["median_range_m"]
    with pytest.raises(TypeError):
        PredictionModel()


def test_detector_blobs_include_the_bird(flyby):
    for t in flyby.times():
        f = flyby.obs(t)["thermal"]
        if f is not None:
            centres = find_blobs(f)[0]
            assert np.hypot(*(centres - flyby.truth(t).targets["thermal"]["center_px"]).T).min() < 6


@pytest.mark.parametrize("sensors,limit", [("mono", 20), ("stereo", 1.5)])
def test_detector_finds_an_unseen_flight(sensors, limit):
    """Whole flights, sparsely sampled for speed. Stereo measures range; a single viewpoint only infers it from size.
    The first 30% goes unanswered: the bird takes off in front of trees, which the training flight never shows."""
    cams = json.loads((CONFIGS / "sensors/stereo.json").read_text()) if sensors == "stereo" else \
        {k: dict(type=k) for k in ("visible", "thermal")}
    cams = SensorConfig({k: {**v, "samples": 1} for k, v in cams.items()})
    seen = [Observation(ScenarioConfig.named(n), cams, fps=5.) for n in ("bird_approach", "bird_climb")]
    model = load_model("detect")()
    model.fit(seen[:1])
    r = score_model(model, seen[1])
    assert r["answered"] > .6 and r["median_cross_m"] < .5 and r["median_m"] < limit

