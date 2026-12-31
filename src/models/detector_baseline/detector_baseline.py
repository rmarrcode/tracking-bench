"""The detection phase of model0 on its own: the same CNN, without the Kalman filter.

Each frame is judged by itself, so a frame where the bird is hidden or lost gets a guess that means nothing; its
confidence is low. Comparing it with model0 shows what tracking adds, and what it costs in time.
"""
import torch
from torch import nn
from ..model0.model0 import Detector, Model0, Track, unbend


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.detector = Detector()      # named as in model0, so that the weights are interchangeable


def place(batch, at, far, sd, confidence):
    """Detections put into the world, each by itself: position (B, T, 3) and factor (B, T, 3, 3) as in PredictionBatch.
    at (B, T, 2): slope at which the bird is seen, see bend. far (B, T): metres. sd (B, T, 3): of at and far."""
    eye, rotation = (torch.as_tensor(batch[k], device=at.device).float()
                     for k in ("camera_position", "camera_rotation"))
    ray = torch.cat([unbend(at), torch.ones_like(far)[..., None]], -1)      # one metre ahead of the camera
    position = eye + (rotation @ (ray * far[..., None])[..., None])[..., 0]
    # An unsure detection has a wide covariance, as in the filter of model0.
    sd = sd / confidence.detach().clamp(min=1e-4)[..., None]
    across = torch.diag_embed(torch.stack([far, far, torch.zeros_like(far)], -1) * sd)
    along = nn.functional.pad((ray * sd[..., 2:])[..., None], (2, 0))
    return position, rotation @ (across + along)


class DetectorBaseline(Model0):
    default_criterion = "detection"
    network = Net

    def predict(self, batch):
        """A DataLoader batch -> Track, where each position is that frame's detection placed in the world."""
        at, far, sd, detections = self.detect(batch)
        return Track(*place(batch, at, far, sd, detections["confidence"]), **detections)

