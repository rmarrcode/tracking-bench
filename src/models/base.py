from abc import ABC, abstractmethod
from dataclasses import dataclass
from time import perf_counter
import numpy as np


@dataclass(frozen=True, eq=False)
class Prediction:
    """Where the bird is, and how sure the model is of it. Both in world axes (east, north, up)."""
    position: np.ndarray    # (3,) metres
    covariance: np.ndarray  # (3, 3) metres^2, of the error in position: large = unsure

    def __post_init__(self):
        p, c = np.array(self.position, float), np.array(self.covariance, float)
        if p.shape != (3,) or not np.isfinite(p).all():
            raise ValueError(f"position must be three finite numbers, got {self.position!r}")
        if c.shape != (3, 3) or not np.isfinite(c).all():
            raise ValueError(f"covariance must be a finite 3x3 matrix, got {self.covariance!r}")
        slack = 1e-8 * np.abs(c).max()  # rounding
        if np.abs(c - c.T).max() > slack or np.linalg.eigvalsh(c).min() < -slack:
            raise ValueError(f"covariance must be symmetric with no negative eigenvalues, got {self.covariance!r}")
        object.__setattr__(self, "position", p)
        object.__setattr__(self, "covariance", c)


@dataclass(frozen=True, eq=False)
class PredictionBatch:
    """Predictions for B clips of T frames, as torch tensors that gradients flow through. Same axes and units as
    Prediction."""
    position: object    # (B, T, 3)
    factor: object      # (B, T, 3, 3), invertible: covariance = factor @ factor^T. float32 keeps the metres across the
    # line of sight and the hundreds of metres along it apart in this form, but not once they are multiplied out

    @property
    def covariance(self):
        return self.factor @ self.factor.mT


class PredictionModel(ABC):
    """Predicts the bird's 3D world position from observations. Strategies inherit from this.

    Models trained by gradient descent (src/experiment.py) take a DataLoader batch in predict() instead of
    one observation, and return a PredictionBatch. They get train() and eval() from here.
    """
    default_criterion = "nll"   # name in CRITERIA of src/experiment.py, used unless --criterion is given

    def train(self, batch, criterion, opt):
        """One optimiser step on a batch. criterion: (true position, PredictionBatch) -> loss tensor, or
        None to train on the extra losses only."""
        import torch    # here, so that the models without gradients do not need it
        predicted = self.predict(batch)
        loss, parts = self.loss(batch, predicted, criterion)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.net.parameters(), 5.)   # one confident mistake can cost thousands
        opt.step()
        return dict(loss=loss.item(), **parts, error_m=self.error(batch, predicted).mean().item())

    def eval(self, batch, criterion):
        """Loss and its parts, the seconds that predict() took, the distance from each predicted position to the
        bird as a (B, T) array in metres and, from models that detect, their box (B, T, 4) and confidence (B, T)."""
        import torch
        with torch.no_grad():
            self.wait()
            start = perf_counter()
            predicted = self.predict(batch)
            self.wait()
            seconds = perf_counter() - start
            loss, parts = self.loss(batch, predicted, criterion)
            found = {k: getattr(predicted, k).cpu().numpy() for k in ("box", "confidence") if hasattr(predicted, k)}
            return dict(loss=loss.item(), **parts, **found, seconds=seconds,
                        error_m=self.error(batch, predicted).cpu().numpy())

    def wait(self):
        """Until the GPU has finished: it works in the background, so a clock read earlier would show too little."""
        import torch
        kind = torch.device(self.device).type
        if kind != "cpu":
            getattr(torch, kind).synchronize()

    def loss(self, batch, predicted, criterion):
        """The criterion plus the model's extra losses, and each part of that sum as a number."""
        track = criterion(self.answer(batch, predicted), predicted)
        parts = {**({} if track is None else dict(track_loss=track)), **self.extra_losses(batch, predicted)}
        if not parts:
            raise ValueError(f"{type(self).__name__} has no losses of its own, so it needs a criterion on the position")
        return sum(q.to(predicted.position.device) for q in parts.values()), {k: q.item() for k, q in parts.items()}

    def extra_losses(self, batch, predicted):
        """{name: loss tensor} to train on besides the criterion, e.g. for detection."""
        return {}

    @staticmethod
    def answer(batch, predicted):
        return predicted.position.new_tensor(batch["position"])

    def error(self, batch, predicted):
        return (predicted.position.detach() - self.answer(batch, predicted)).norm(dim=-1)

    @abstractmethod
    def predict(self, obs):
        """obs: {sensor: Frame or None}, given in time order. Returns a Prediction (position and its 3x3 covariance),
        or None if unknown."""

