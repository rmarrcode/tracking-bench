import json
import numpy as np
import pytest
from src import experiment as benchmark
from src.evaluate import average_precision
from src.models.base import PredictionBatch
from src.experiment import DataLoader, nll
from util import observe


def test_loader_gives_the_bird_position_and_camera_pose_of_each_frame(tmp_path):
    run = observe("bird_flyby", 5).save(tmp_path / "bird_flyby", log=None, aux=False)
    batch = next(iter(DataLoader(tmp_path, batch=2, clip=4, stride=1, shuffle=False)))
    assert batch["position"].shape == batch["camera_position"].shape == (2, 4, 3)
    assert batch["camera_rotation"].shape == (2, 4, 3, 3)
    assert all(batch[k].dtype == np.float32 for k in ("position", "camera_position", "camera_rotation"))

    rows = [json.loads(line) for line in (run / "truth" / "visible.jsonl").read_text().splitlines()]
    birds = [r["targets"][0] for r in rows]
    for b in range(2):      # clip b starts at frame b
        assert np.allclose(batch["position"][b], [q["position"] for q in birds[b:b + 4]])

    # the formula in the DataLoader docstring puts the bird where the image shows it
    right, down, forward = np.moveaxis(np.einsum("btji,btj->bti", batch["camera_rotation"],
                                                 batch["position"] - batch["camera_position"]), -1, 0)
    c = json.loads((run / "sensor" / "calibration.json").read_text())["visible"]
    pixel = np.stack([right / forward * c["fx"] + c["cx"], down / forward * c["fy"] + c["cy"]], -1)
    centre = np.array([[q["center_px"] for q in birds[b:b + 4]] for b in range(2)])
    assert (forward > 0).all()
    # lens distortion is ignored and the pose is for the middle row, so allow a few mrad
    assert np.abs(pixel - centre).max() < 5e-3 * c["fx"]


def test_flights_rendered_with_other_cameras_are_not_reused(tmp_path):
    render = lambda: benchmark.occulusion_data_cache([], tmp_path, [], ["bird_dive"], frames=2, clip=2)
    render()
    assert len(render().clips) == 1                     # the same cameras: reused
    file = tmp_path / "bird_dive/truth/run.json"
    saved = json.loads(file.read_text())
    saved["config"]["visible"]["angles"][1][1] += 1     # a camera that turned
    file.write_text(json.dumps(saved))
    with pytest.raises(ValueError, match="other cameras"):
        render()


def test_model_bends_rays_the_way_the_lens_does():
    torch = pytest.importorskip("torch")
    from src.models.model0.model0 import bend, unbend
    from src.scenarios import ScenarioConfig, SensorConfig
    cam = SensorConfig.named("default", "bird_dive").camera("visible", ScenarioConfig.named("bird_dive"))
    slope = torch.tensor([[0., 0], [.01, -.005], [-.014, .01]]).double()
    o, R = cam.pose(np.zeros(3))
    ahead = np.concatenate([slope.numpy(), np.ones((3, 1))], 1)
    seen = (cam.project(o + np.einsum("tij,tj->ti", R, ahead), np.zeros(3))[0] - [cam.cx, cam.cy]) / cam.f
    assert np.abs(bend(slope).numpy() - seen).max() * cam.f < .05        # pixels, of about 7
    assert (unbend(bend(slope)) - slope).abs().max() * cam.f < .001


def test_criterion_is_the_gaussian_likelihood_of_the_covariance():
    torch = pytest.importorskip("torch")
    factor = torch.tensor([[2., 0, 0], [1, 3, 0], [0, 5, 100]])
    miss = torch.tensor([1., -2, 50])
    predicted = PredictionBatch(torch.zeros(1, 1, 3), factor[None, None])
    want = torch.distributions.MultivariateNormal(torch.zeros(3), predicted.covariance[0, 0]).log_prob(miss)
    assert float(nll(miss[None, None], predicted)) == pytest.approx(float(-want) - 1.5 * np.log(2 * np.pi), abs=1e-3)


def test_hidden_answer_and_later_frames_do_not_reach_the_prediction(tmp_path):
    torch = pytest.importorskip("torch")
    from src.models.model0.model0 import Model0
    observe("bird_flyby", 4).save(tmp_path / "bird_flyby", log=None, aux=False)
    batch = next(iter(DataLoader(tmp_path, batch=1, clip=4)))
    torch.manual_seed(0)
    model = Model0("cpu")
    torch.nn.init.zeros_(model.net.detector.where.bias)     # sure of its detections, so that they move the track
    with torch.no_grad():
        before = model.predict(batch).position
        for key in ("position", "box", "has_box", "visibility"):
            batch[key] = np.zeros_like(batch[key])
        batch["image"][:, 3] = 255 - batch["image"][:, 3]
        after = model.predict(batch).position
    assert torch.equal(before[:, :3], after[:, :3]) and not torch.equal(before[:, 3], after[:, 3])


def flight(frames=60):
    """A bird crossing at 12 m/s in front of a turning camera, and perfect detections of it."""
    torch = pytest.importorskip("torch")
    time = torch.arange(frames).double() / 30
    bird = torch.stack([12 * time - 1, 900 - 5 * time, 3 + time], -1)
    a = .012 * time
    zero, one = 0 * a, 0 * a + 1
    rotation = torch.stack([a.cos(), zero, a.sin(), -a.sin(), zero, a.cos(), zero, -one, zero], -1)
    rotation = rotation.unflatten(-1, (3, 3))
    eye = torch.stack([time, zero, 2 + zero], -1)
    right, down, far = torch.einsum("tji,tj->ti", rotation, bird - eye).unbind(-1)
    sd = torch.tensor([6e-5, 6e-5, 20.]).expand(frames, 3)
    return bird, dict(at=torch.stack([right / far, down / far], -1), far=far, sd=sd, confidence=one, delivered=one,
                      time=time, eye=eye, rotation=rotation)


def track(seen):
    from src.models.model0.model0 import KalmanFilter
    position, factor = KalmanFilter()(**{k: v[None] for k, v in seen.items()})
    return position[0].detach(), factor[0].detach()


@pytest.mark.parametrize("lost", ["delivered", "confidence"])
def test_filter_carries_the_track_through_a_gap_and_grows_less_sure(lost):
    bird, seen = flight()
    seen[lost] = seen[lost].clone()
    seen[lost][40:] = 0
    seen["at"][40:], seen["far"][40:] = .01, 300.       # nonsense, to be ignored
    position, factor = track(seen)
    miss = (position - bird).norm(dim=-1)
    moved = (bird[-1] - bird[39]).norm()
    assert miss[39] < 5 and miss[-1] < miss[39] + .25 * moved
    size = (factor @ factor.mT).diagonal(dim1=-2, dim2=-1).sum(-1)
    assert (size[40:].diff() > 0).all()


def test_filter_shrugs_off_one_wrong_detection():
    bird, seen = flight()
    seen["at"][50] += .01                               # 9 m to the side, claimed to be exact
    assert (track(seen)[0] - bird).norm(dim=-1)[50:].max() < 5


def test_track_and_detection_are_trained_at_the_same_time(tmp_path):
    torch = pytest.importorskip("torch")
    from src.models.model0.model0 import Model0
    observe("bird_flyby", 4).save(tmp_path / "bird_flyby", log=None, aux=False)
    batch = next(iter(DataLoader(tmp_path, batch=1, clip=4)))
    torch.manual_seed(0)
    model = Model0("cpu")
    result = model.predict(batch)
    model.loss(batch, result, nll)[0].backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in model.net.parameters())

    model.net.zero_grad()       # the track alone reaches the detector through the filter
    nll(model.answer(batch, result := model.predict(batch)), result).backward()
    assert model.net.detector.features[0].weight.grad.abs().sum() > 0

    opt = torch.optim.Adam(model.net.parameters(), lr=3e-3)
    stats = [model.train(batch, nll, opt) for _ in range(60)]
    assert stats[-1]["detection_loss"] < .5 * stats[0]["detection_loss"]
    assert stats[-1]["track_loss"] < stats[0]["track_loss"]
    assert stats[-1]["loss"] == pytest.approx(sum(v for k, v in stats[-1].items() if k.endswith("_loss")), rel=1e-4)

    box, true = model.predict(batch).box.detach().numpy(), batch["box"]
    shown = batch["delivered"] & batch["has_box"]
    assert np.abs(box - true)[shown].max() < 12


def test_training_is_saved_and_continued(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("wandb")
    monkeypatch.setattr(benchmark, "ROOT", tmp_path / "occlusion_exp")
    monkeypatch.setenv("WANDB_MODE", "disabled")
    monkeypatch.setattr(benchmark, "TRAIN_FLIGHTS", ("bird_dive",))
    file = tmp_path / "occlusion_exp/model_artifacts/model0/checkpoint.pt"
    steps = []
    for epochs in (1, 2, 2):        # the third run has nothing left to do
        benchmark.main(["--sets", "1", "--frames", "16", "--epochs", str(epochs)])
        saved = torch.load(file)
        steps.append((saved["epoch"], int(saved["opt"]["state"][0]["step"])))
    assert steps == [(1, 1), (2, 2), (2, 2)]


@pytest.mark.parametrize("cuda, mps, want", [(True, False, "cuda"), (False, True, "mps"), (False, False, "cpu")])
def test_a_gpu_is_used_if_there_is_one(monkeypatch, cuda, mps, want):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: mps)
    assert benchmark.pick_device().type == want
    assert benchmark.pick_device("cpu").type == "cpu"
    if not cuda:
        with pytest.raises(SystemExit, match="not available"):
            benchmark.pick_device("cuda:1")



def test_detector_baseline_is_the_detection_phase_of_model0(tmp_path):
    torch = pytest.importorskip("torch")
    from src.models.model0.model0 import Model0, bend
    from src.models.detector_baseline.detector_baseline import DetectorBaseline
    observe("bird_flyby", 4).save(tmp_path / "bird_flyby", log=None, aux=False)
    batch = next(iter(DataLoader(tmp_path, batch=1, clip=4)))
    both, alone = Model0("cpu"), DetectorBaseline("cpu")
    alone.net.detector.load_state_dict(both.net.detector.state_dict())
    with torch.no_grad():
        a, b = both.predict(batch), alone.predict(batch)
    assert all(torch.equal(getattr(a, k), getattr(b, k)) for k in ("heat", "sizes", "confidence", "box", "far"))

    # the position lies on the ray through the middle of the box, at the detected distance
    q = np.einsum("btji,btj->bti", batch["camera_rotation"], b.position.numpy() - batch["camera_position"])
    assert np.allclose(q[..., 2], b.far[..., 0], rtol=1e-4)
    seen = bend(torch.tensor(q[..., :2] / q[..., 2:])).numpy()
    c = json.loads((tmp_path / "bird_flyby/sensor/calibration.json").read_text())["visible"]
    box, (h, w) = b.box.numpy(), batch["image"].shape[2:4]
    middle = (box[..., :2] + box[..., 2:]) / 2 - [(w - 1) / 2, (h - 1) / 2]
    assert np.abs(seen * c["fx"] - middle).max() < .1


@pytest.mark.parametrize("name", ["model0", "detector_baseline"])
def test_detection_criterion_trains_only_the_detector(tmp_path, name):
    torch = pytest.importorskip("torch")
    observe("bird_flyby", 4).save(tmp_path / "bird_flyby", log=None, aux=False)
    batch = next(iter(DataLoader(tmp_path, batch=1, clip=4)))
    torch.manual_seed(0)
    model = benchmark.get_model(name, "cpu")
    before = {k: v.clone() for k, v in model.net.state_dict().items()}
    opt = torch.optim.Adam(model.net.parameters(), lr=3e-3)
    stats = [model.train(batch, benchmark.CRITERIA["detection"], opt) for _ in range(40)]
    assert "track_loss" not in stats[0]
    assert stats[-1]["detection_loss"] < .5 * stats[0]["detection_loss"]
    changed = {k.split(".")[0] for k, v in model.net.state_dict().items() if not torch.equal(v, before[k])}
    assert changed == {"detector"}


def test_models_are_compared_on_the_same_batches_and_late_ones_catch_up(tmp_path, monkeypatch, capsys):
    torch = pytest.importorskip("torch")
    pytest.importorskip("wandb")
    from src.models.model0.model0 import Model0
    monkeypatch.setattr(benchmark, "ROOT", tmp_path / "occlusion_exp")
    monkeypatch.setenv("WANDB_MODE", "disabled")
    monkeypatch.setattr(benchmark, "TRAIN_FLIGHTS", ("bird_dive",))
    seen, train = [], Model0.train
    monkeypatch.setattr(Model0, "train", lambda self, batch, *a: (
        seen.append((type(self).__name__, batch["time"].tolist())), train(self, batch, *a))[1])
    run = lambda *a: benchmark.main(["--sets", "1", "--frames", "48", "--device", "cpu", *a])
    run("--model", "model0", "--epochs", "1")
    seen.clear()
    capsys.readouterr()
    run("--model", "model0", "detector_baseline", "--epochs", "2")
    late = ["DetectorBaseline"] * 2
    assert [k for k, _ in seen] == late + ["Model0"] * 2 + late     # epoch 1, then epoch 2 of both
    assert [t for _, t in seen[2:4]] == [t for _, t in seen[4:]]
    out = capsys.readouterr().out
    first, second = out.split("\nepoch 1\n")[1].split("\nepoch 2\n")
    assert "model0" not in first and "model0" in second and "detector_baseline" in second and "ms_per_frame" in second
    for name in ("model0", "detector_baseline"):
        assert torch.load(tmp_path / f"occlusion_exp/model_artifacts/{name}/checkpoint.pt")["epoch"] == 2


DETECTORS = ["yolox", "detr", "rtdetr"]
STEPS = dict(yolox=80, detr=250, rtdetr=150)


@pytest.mark.parametrize("name", DETECTORS)
def test_detector_learns_where_the_bird_is_and_when_it_is_not_there(tmp_path, name):
    torch = pytest.importorskip("torch")
    observe("bird_flyby", 4).save(tmp_path / "bird_flyby", log=None, aux=False)
    batch = next(iter(DataLoader(tmp_path, batch=1, clip=4)))
    x, y = (int(v) for v in batch["box"][0, 0, :2] - [90, 50])      # only the part around the bird, for speed
    x, y = min(max(x, 0), 480 - 160), min(max(y, 0), 360 - 128)
    batch["image"], batch["box"] = batch["image"][:, :, y:y + 128, x:x + 160].copy(), batch["box"] - [x, y, x, y]
    batch["delivered"] = np.array([[True, True, True, False]])
    batch["image"][0, 2] = batch["image"][0, 2, :1, :1]     # nothing to see
    batch["image"][0, 3] = 0
    batch["visibility"][0, 2] = 0
    torch.manual_seed(0)
    model = benchmark.get_model(name, "cpu")
    model.loss(batch, model.predict(batch), benchmark.detection)[0].backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in model.net.parameters())

    opt = torch.optim.Adam(model.net.parameters(), lr=3e-4)
    stats = [model.train(batch, benchmark.detection, opt) for _ in range(STEPS[name])]
    assert set(stats[0]) == {"loss", "detection_loss", "box_loss", "distance_loss", "error_m"}
    with torch.no_grad():
        found = model.predict(batch)
    sure = found.confidence[0].tolist()
    assert min(sure[:2]) > sure[2] and sure[3] == 0
    assert np.abs(found.box.numpy() + .5 - batch["box"])[0, :2].max() < 6       # pixels
    # the position lies at the detected distance
    q = np.einsum("btj,btj->bt", batch["camera_rotation"][..., 2], found.position.numpy() - batch["camera_position"])
    assert np.allclose(q, found.far[..., 0], rtol=1e-4)


@pytest.mark.parametrize("name", DETECTORS)
def test_detector_copes_with_batches_without_a_bird_and_ignores_the_answer(name):
    torch = pytest.importorskip("torch")
    rng, frames = np.random.default_rng(0), (1, 2)
    batch = dict(image=rng.integers(0, 255, (*frames, 90, 120, 3), np.uint8), delivered=np.ones(frames, bool),
                 box=np.zeros((*frames, 4), np.float32), has_box=np.zeros(frames, bool),
                 visibility=np.zeros(frames, np.float32), position=np.full((*frames, 3), 500, np.float32),
                 camera_position=np.zeros((*frames, 3), np.float32),
                 camera_rotation=np.tile(np.eye(3, dtype=np.float32), (*frames, 1, 1)))
    model = benchmark.get_model(name, "cpu")
    loss, parts = model.loss(batch, before := model.predict(batch), benchmark.detection)
    loss.backward()
    assert loss.isfinite() and parts["box_loss"] == parts["distance_loss"] == 0
    assert all(p.grad is None or p.grad.isfinite().all() for p in model.net.parameters())
    seen = {k: batch[k] for k in ("image", "delivered", "camera_position", "camera_rotation")}
    assert torch.equal(model.predict(seen).box, before.box)


def test_average_precision_rewards_sure_hits_and_punishes_sure_misses():
    ap = lambda *rows: average_precision(*map(np.array, zip(*rows)))
    hit, miss = (lambda sure: (.8, sure, True)), (lambda sure: (.2, sure, True))
    empty = lambda sure: (0., sure, False)
    assert ap(hit(.9), hit(.8), empty(.1)) == 1
    assert ap(hit(.09), hit(.08), empty(.01)) == 1      # only the order of the confidences counts
    assert ap(hit(.9), miss(.8)) == .5                  # one of two birds found
    assert ap(hit(.5), empty(.9)) == .5                 # surest where there is no bird
    assert np.isnan(ap(empty(.5)))


def test_true_boxes_score_full_marks_and_hidden_or_lost_frames_do_not_count_as_found():
    true = np.array([[[10, 10, 20, 20]] * 4], np.float32)
    batch = dict(box=true, has_box=np.array([[True, True, True, False]]),
                 delivered=np.array([[True, False, True, True]]), visibility=np.array([[1, 1, 0, 0]], np.float32))
    rows = benchmark.detection_scores(batch, true - .5, np.ones((1, 4)))
    assert [(float(q), bool(there)) for q, _, there in rows] == [(1, True), (0, False), (0, False)]


def test_detectors_are_compared_on_detection_alone(tmp_path, monkeypatch, capsys):
    pytest.importorskip("torch")
    pytest.importorskip("wandb")
    monkeypatch.setattr(benchmark, "ROOT", tmp_path / "occlusion_exp")
    monkeypatch.setenv("WANDB_MODE", "disabled")
    monkeypatch.setattr(benchmark, "TRAIN_FLIGHTS", ("bird_dive",))
    names = ["detector_baseline", *DETECTORS]
    benchmark.main(["--model", *names, "--criterion", "detection", "--sets", "1", "--frames", "16", "--epochs", "1",
                    "--device", "cpu"])
    head, *rows = capsys.readouterr().out.split("\nepoch 1\n")[1].splitlines()[:5]
    assert head.split()[:3] == ["ap50", "ap", "iou"] and "track_loss" not in head
    assert [r.split()[0] for r in rows] == names and all("-" not in r.split() for r in rows)

