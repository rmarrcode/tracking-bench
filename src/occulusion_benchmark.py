"""Occlusion benchmark: renders flights under random conditions and artifacts once, serves them as batches of short
clips, and trains a model on them.

    python -m src.occulusion_benchmark --model model0

Running it again reuses what is rendered and continues from the last finished epoch.
"""
import argparse
import importlib
import json
from pathlib import Path
import cv2
import numpy as np
from .conditions import CONDITIONS, resolve
from .evaluate import HIDDEN, load_truth
from .interface import Observation
from .scenarios import SCENARIOS, ScenarioConfig, SensorConfig
from .sensors import ARTIFACTS

TEST_FLIGHTS = ("bird_flyby",)      # held out for testing
TRAIN_FLIGHTS = tuple(f for f in SCENARIOS if f not in TEST_FLIGHTS)
ROOT = Path("occlusion_exp")


class DataLoader:
    """Batches of clips (consecutive frames of one flight) from every run saved in the folder `path`.

    Each batch is a dict of arrays, B clips by T frames:
        image            (B, T, H, W, 3) uint8 BGR; all zero where the frame was lost
        delivered        (B, T) bool: False where the frame was lost
        box              (B, T, 4) float32: full extent of the bird [x0, y0, x1, y1] in pixels, given even while it is
                         hidden
        has_box          (B, T) bool: False where the bird is out of view or too small to cover a pixel centre; box is
                         then zero
        visibility       (B, T) float32: fraction of the bird that is not occluded, 0 to 1
        position         (B, T, 3) float32: centre of the bird in the world [east, north, up], metres, given even while
                         it is hidden or the frame was lost. This is the answer: a training target, not a model input
        time             (B, T) float32: when the frame was taken, seconds from the start of the flight; given even
                         where the frame was lost
        camera_position  (B, T, 3) float32: the camera in the same world frame, metres
        camera_rotation  (B, T, 3, 3) float32: columns are the camera's right, down and forward axes in the world,
                         so the bird relative to the camera, as [right, down, forward] in metres, is
                         np.einsum("btji,btj->bti", camera_rotation, position - camera_position)

    Clips start every `stride` frames (default: half a clip). Each pass over the loader shuffles them differently.
    """

    def __init__(self, path, batch=4, clip=16, stride=None, shuffle=True, seed=0, sensor="visible"):
        self.batch, self.clip, self.shuffle, self.sensor = batch, clip, shuffle, sensor
        self.rng = np.random.default_rng(seed)
        self.runs = sorted(p.parents[1] for p in Path(path).glob("*/truth/run.json"))
        self.truth = [load_truth(r, sensor) for r in self.runs]
        self.clips = [(k, i) for k, rows in enumerate(self.truth)
                      for i in range(0, len(rows) - clip + 1, stride or max(clip // 2, 1))]
        if not self.clips:
            raise ValueError(f"no clips of {clip} frames in {path}")
        c = json.loads((self.runs[0] / "sensor" / "calibration.json").read_text())[sensor]
        self.shape = c["height"], c["width"], 3

    def __len__(self):
        return -(-len(self.clips) // self.batch)

    def __iter__(self):
        order = self.rng.permutation(len(self.clips)) if self.shuffle else np.arange(len(self.clips))
        for i in range(0, len(order), self.batch):
            clips = [self._load(*self.clips[j]) for j in order[i:i + self.batch]]
            yield {key: np.stack([c[key] for c in clips]) for key in clips[0]}

    def _load(self, run, start):
        rows = self.truth[run][start:start + self.clip]
        birds = [r["targets"][0] for r in rows]
        return dict(
            image=np.stack([self._image(run, r) for r in rows]),
            delivered=np.array([r["delivered"] for r in rows]),
            box=np.array([b["bbox_amodal"] or [0] * 4 for b in birds], np.float32),
            has_box=np.array([b["bbox_amodal"] is not None for b in birds]),
            visibility=np.array([b["visibility"] for b in birds], np.float32),
            position=np.array([b["position"] for b in birds], np.float32),
            time=np.array([r["t0"] for r in rows], np.float32),
            camera_position=np.array([r["camera_position"] for r in rows], np.float32),
            camera_rotation=np.array([r["camera_rotation"] for r in rows], np.float32))

    def _image(self, run, row):
        if not row["delivered"]:
            return np.zeros(self.shape, np.uint8)
        file = self.runs[run] / "sensor" / self.sensor / f"{row['frame']:06d}.png"
        image = cv2.imread(str(file))
        if image is None:
            raise FileNotFoundError(file)
        return image


def occulusion_data_cache(conditions, path, artifacts=ARTIFACTS, flights=TRAIN_FLIGHTS, frames=None, **loader_kw):
    """DataLoader over `flights` seen under `conditions` with `artifacts` on. Flights not yet in `path` are rendered
    and saved there, each with a viewer.html."""
    path, conditions = Path(path), resolve(conditions)
    for flight in flights:
        out, partial = path / flight, path / "partial" / flight
        scenario = ScenarioConfig.named(flight)
        o = Observation(scenario, SensorConfig.default(scenario), artifacts, frames=frames, conditions=conditions)
        if out.exists():
            saved = json.loads((out / "truth" / "run.json").read_text())
            if (saved["conditions"], saved["artifacts"], saved["frames"]) != (conditions, sorted(o.artifacts), o.frames):
                raise ValueError(f"{out} was rendered with other conditions, artifacts or frames; "
                                 "delete it or use another path")
        else:
            o.save(partial, aux=False)      # renamed only when complete, so an interrupted render is never reused
            partial.rename(out)
            partial.parent.rmdir()
        if not (out / "viewer.html").exists():
            Observation.write_viewer(out)
    return DataLoader(path, **loader_kw)


def random_sets(split, count, flights, seed, frames=None, **loader_kw):
    """One DataLoader per set. Each condition and each artifact has a 25 percent chance of being on in a set."""
    rng = np.random.default_rng(seed)   # fixed, so running again draws the same sets and reuses what is rendered
    loaders = []
    for i in range(count):
        conditions = [name for name in CONDITIONS if rng.random() < .25]
        artifacts = [name for name in ARTIFACTS if rng.random() < .25]
        path = ROOT / split / str(i)
        print(f"{i + 1}/{count} {path}: {', '.join(conditions) or 'no conditions'}; "
              f"artifacts: {', '.join(artifacts) or 'none'}", flush=True)
        loaders.append(occulusion_data_cache(conditions, path, artifacts, flights, frames, **loader_kw))
    print(f"{split}: {sum(len(q.clips) for q in loaders)} clips in {sum(map(len, loaders))} batches")
    return loaders


def mixed(loaders, rng):
    """Every batch of every loader once, in random order. A batch stays within one set: image sizes differ between
    sets."""
    passes = [iter(q) for q in loaders]
    for k in rng.permutation(np.repeat(np.arange(len(loaders)), [len(q) for q in loaders])):
        yield next(passes[k])


def nll(position, predicted):
    """Gaussian negative log likelihood, up to a constant: trains the covariance as well as the position."""
    import torch
    miss = torch.linalg.solve(predicted.factor, (position - predicted.position)[..., None])[..., 0]
    return (.5 * miss.square().sum(-1) + torch.linalg.det(predicted.factor).abs().log()).mean()


def mse(position, predicted):
    """Squared distance in units of (100 m)^2, so that it does not drown the losses a model adds. Does not train the
    covariance."""
    return ((position - predicted.position) / 100).square().sum(-1).mean()


CRITERIA = dict(nll=nll, mse=mse)


def pick_device(name=None):
    """The device called `name`; by default an NVIDIA or Apple GPU if there is one, else the CPU."""
    import torch
    available = dict(cuda=torch.cuda.is_available(), mps=torch.backends.mps.is_available(), cpu=True)
    device = torch.device(name or next(k for k, there in available.items() if there))
    if not available.get(device.type):
        raise SystemExit(f"--device {name}: not available here; "
                         f"this machine has {', '.join(k for k, there in available.items() if there)}")
    return device


def get_model(name, device):
    """A fresh model on `device`: class Model0 of src/models/model0/model0.py for "model0"."""
    return getattr(importlib.import_module(f"{__package__}.models.{name}.{name}"), name.capitalize())(device)


def save_checkpoint(path, model, opt, epoch, run_id):
    import torch
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".partial")      # renamed only when complete, so an interrupted save loses nothing
    torch.save(dict(model=model.net.state_dict(), opt=opt.state_dict(), epoch=epoch, run_id=run_id), partial)
    partial.replace(path)


def test_model(model, loaders, criterion):
    """Mean of the loss and its parts, and median position error over all frames, those that show the bird and those
    that do not."""
    losses, errors, unseen = [], [], []
    for loader in loaders:
        for batch in loader:
            result = model.eval(batch, criterion)
            errors.append(result.pop("error_m").ravel())
            losses.append(result)
            unseen.append((~batch["delivered"] | (batch["visibility"] < HIDDEN)).ravel())
    errors, unseen = np.concatenate(errors), np.concatenate(unseen)
    out = {key: np.mean([q[key] for q in losses]) for key in losses[0]}
    out["error_m"] = np.median(errors)
    for name, rows in (("seen", errors[~unseen]), ("unseen", errors[unseen])):
        if len(rows):
            out[f"error_{name}_m"] = np.median(rows)
    return {key: float(value) for key, value in out.items()}


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m src.occulusion_benchmark")
    parser.add_argument("--model", default="model0", help="a folder in src/models")
    parser.add_argument("--epochs", type=int, default=10000, help="in total, counting those already done")
    parser.add_argument("--criterion", choices=CRITERIA, default="nll")
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--sets", type=int, default=100, help="random sets to render, for training and for testing each")
    parser.add_argument("--frames", type=int, help="frames per flight (default: the whole flight)")
    parser.add_argument("--device", help="cuda, cuda:1, mps or cpu (default: a GPU if there is one)")
    args = parser.parse_args(argv)
    import torch    # here, so that the data can be used without them
    import wandb

    device = pick_device(args.device)
    print(f"running on {device}" + (f" ({torch.cuda.get_device_name(device)})" if device.type == "cuda" else ""))
    model = get_model(args.model, device)   # first: a bad name fails before rendering
    criterion = CRITERIA[args.criterion]
    opt = torch.optim.Adam(model.net.parameters(), lr=args.lr)
    file = ROOT / "model_artifacts" / args.model / "checkpoint.pt"
    done, run_id = 0, None
    if file.exists():
        saved = torch.load(file, map_location=model.device)
        model.net.load_state_dict(saved["model"])
        opt.load_state_dict(saved["opt"])
        for group in opt.param_groups:
            group["lr"] = args.lr
        done, run_id = saved["epoch"], saved["run_id"]
        print(f"continuing {file} after epoch {done}")

    train = random_sets("train", args.sets, TRAIN_FLIGHTS, seed=0, frames=args.frames)
    test = random_sets("test", args.sets, TEST_FLIGHTS, seed=1, frames=args.frames, shuffle=False, stride=16)

    with wandb.init(project="occlusion_exp", name=args.model, id=run_id, resume="allow",
                    config={**vars(args), "device": str(device)}, allow_val_change=True, dir=ROOT) as run:
        for epoch in range(done + 1, args.epochs + 1):
            for batch in mixed(train, np.random.default_rng(epoch)):
                stats = model.train(batch, criterion, opt)
                run.log({"epoch": epoch, **{f"train/{k}": v for k, v in stats.items()}})
            results = test_model(model, test, criterion)
            run.log({"epoch": epoch, **{f"test/{k}": v for k, v in results.items()}})
            save_checkpoint(file, model, opt, epoch, run.id)
            print(f"epoch {epoch}: " + ", ".join(f"{k} {v:.3g}" for k, v in results.items()), flush=True)


if __name__ == "__main__":
    main()
