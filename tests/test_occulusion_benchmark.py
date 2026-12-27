import json
import numpy as np
import pytest
from src import occulusion_benchmark as benchmark
from src.models.base import PredictionBatch
from src.occulusion_benchmark import DataLoader, nll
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
    monkeypatch.chdir(tmp_path)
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

