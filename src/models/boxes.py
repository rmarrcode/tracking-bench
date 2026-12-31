"""What the box detectors (detr, rtdetr, yolox) share: a backbone, box losses, and the step from a box to a position.

They are compact versions trained from scratch, like detector_baseline, not the published networks or weights. There is
at most one bird in an image, so matching guesses to truth means picking the cheapest guess, and no duplicates have to
be removed: the detection is simply the guess with the highest score.
"""
from dataclasses import dataclass
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from ..evaluate import HIDDEN
from ..scenarios import VISIBLE
from .base import PredictionBatch, PredictionModel
from .detector_baseline.detector_baseline import place
from .model0.model0 import EDGE, FAR_SD, RANGE, within

L1_WEIGHT, IOU_WEIGHT = 5., 2.      # as in DETR and RT-DETR
BIRD = 12 / 480                     # width of a typical bird as a fraction of the image width
RARE = float(np.log(.01 / .99))     # first score of a guess: most of them show no bird


@dataclass(frozen=True, eq=False)
class Guesses:
    """Q guesses for each of N images."""
    score: object           # (N, Q) logit that this guess is the bird
    box: object             # (N, Q, 4) centre x, y, width, height as fractions of the image
    measured: object = None  # (N, Q, 3) raw distance and sds, see BoxModel.read; None for layers that do not judge it
    cells: object = None    # (Q, 3) centre x, y and size of the grid cell of each guess in pixels, if it has one


@dataclass(frozen=True, eq=False)
class Truth:
    """The answer for each of N images. box and far count only where the bird is seen."""
    seen: object            # (N,) bool
    box: object             # (N, 4) as in Guesses
    far: object             # (N,) metres along the camera axis
    shape: tuple            # height and width of the image


@dataclass(frozen=True, eq=False)
class Detections(PredictionBatch):
    """Where the bird is in the world, and the detections that was worked out from."""
    confidence: object      # (B, T) 0 to 1
    box: object             # (B, T, 4) [x0, y0, x1, y1] in pixels, counted from pixel centres as in model0
    far: object             # (B, T, 2) distance along the camera axis and its sd, metres
    layers: list            # Guesses of each layer that is trained, for all B*T images; the last gave the detections


def corners(box):
    """Centre and size (..., 4) -> x0, y0, x1, y1."""
    return torch.cat([box[..., :2] - box[..., 2:] / 2, box[..., :2] + box[..., 2:] / 2], -1)


def overlap(a, b):
    """IoU and generalised IoU of boxes (..., 4), given as centre and size."""
    area = a[..., 2:].prod(-1) + b[..., 2:].prod(-1)
    a, b = corners(a), corners(b)
    inside = (torch.minimum(a[..., 2:], b[..., 2:]) - torch.maximum(a[..., :2], b[..., :2])).clamp(min=0).prod(-1)
    hull = (torch.maximum(a[..., 2:], b[..., 2:]) - torch.minimum(a[..., :2], b[..., :2])).prod(-1).clamp(min=1e-9)
    union = (area - inside).clamp(min=1e-9)
    iou = inside / union
    return iou, iou - (hull - union) / hull


def pick(values, i):
    """values (N, Q, ...), i (N,) -> (N, ...)."""
    return values[torch.arange(len(i), device=i.device), i]


def mean(loss, rows):
    return (loss * rows).sum() / rows.sum().clamp(min=1)


def mlp(*widths):
    layers = [q for a, b in zip(widths, widths[1:]) for q in (nn.Linear(a, b), nn.ReLU())]
    return nn.Sequential(*layers[:-1])


def start_at(layer, bias):
    """Makes the last layer of a head give `bias` at first, whatever it sees."""
    nn.init.zeros_(layer.weight)
    with torch.no_grad():
        layer.bias.copy_(torch.as_tensor(bias).expand_as(layer.bias))


def norm(width):
    return nn.GroupNorm(8, width)   # not batch norm: the frames of a clip are nearly the same image


def conv(a, b, size=3, stride=1):
    return nn.Sequential(nn.Conv2d(a, b, size, stride, size // 2, bias=False), norm(b), nn.SiLU())


class Residual(nn.Module):
    def __init__(self, a, b, stride=1):
        super().__init__()
        self.body = nn.Sequential(conv(a, b, 3, stride), nn.Conv2d(b, b, 3, 1, 1, bias=False), norm(b))
        self.skip = nn.Identity() if a == b and stride == 1 else nn.Conv2d(a, b, 1, stride, bias=False)

    def forward(self, x):
        return F.silu(self.body(x) + self.skip(x))


class Backbone(nn.Module):
    """A small ResNet. Image (N, 3, H, W) in 0 to 1 -> features at strides 8, 16 and 32."""
    widths = 96, 128, 128
    strides = 8, 16, 32

    def __init__(self, stages=3):
        """stages: 2 to stop at stride 16."""
        super().__init__()
        self.widths = self.widths[:stages]
        self.stem, last, layers = nn.Sequential(conv(3, 24, 3, 2), Residual(24, 48, 2)), 48, []
        for w in self.widths:
            layers.append(nn.Sequential(Residual(last, w, 2), Residual(w, w)))
            last = w
        self.stages = nn.ModuleList(layers)

    def forward(self, image):
        x, out = self.stem((image - .5) * 4), []
        for stage in self.stages:
            x = stage(x)
            out.append(x)
        return out


class Pyramid(nn.Module):
    """Passes features from coarse to fine and back (FPN and PAN), so that every level knows what the others saw."""

    def __init__(self, width, levels=3):
        super().__init__()
        self.down = nn.ModuleList(Residual(2 * width, width) for _ in range(levels - 1))
        self.shrink = nn.ModuleList(conv(width, width, 3, 2) for _ in range(levels - 1))
        self.up = nn.ModuleList(Residual(2 * width, width) for _ in range(levels - 1))

    def forward(self, levels):
        levels = list(levels)       # fine to coarse
        for i in reversed(range(len(levels) - 1)):
            coarse = F.interpolate(levels[i + 1], levels[i].shape[-2:])
            levels[i] = self.down[i](torch.cat([levels[i], coarse], 1))
        for i in range(len(levels) - 1):
            levels[i + 1] = self.up[i](torch.cat([levels[i + 1], self.shrink[i](levels[i])], 1))
        return levels


def cell_centres(h, w, device):
    """(h*w, 2) x, y of the cells of a feature map as fractions of the image, row by row."""
    x, y = (torch.arange(w, device=device) + .5) / w, (torch.arange(h, device=device) + .5) / h
    return torch.stack([x.repeat(h), y.repeat_interleave(w)], -1)


def wave_encoding(at, width):
    """Positions (..., 2) in 0 to 1 -> (..., width) sines and cosines of them."""
    # from half a wave across the image to 8: faster ones would change too much from one cell to the next
    rates = np.pi * 16. ** (torch.arange(width // 4, device=at.device) / (width // 4 - 1))
    angle = (at[..., None] * rates).flatten(-2)
    return torch.cat([angle.sin(), angle.cos()], -1)


class BoxModel(PredictionModel):
    """A detector that looks at each frame by itself. Its `network` turns images (N, 3, H, W) into a list of Guesses,
    one for each layer that is trained; the last one is the answer.

    The distance is judged from detached features: one overconfident distance can cost thousands, and must not undo what
    the network has learned about detection."""
    default_criterion = "detection"
    network = None

    def __init__(self, device="cpu"):
        self.device = device
        self.net = self.network().to(device)

    def _put(self, value):
        return torch.as_tensor(value, device=self.device).float()

    def read(self, guesses, i, shape):
        """Slope at which the bird is seen (N, 2), distance (N,) and sd of both (N, 3), from guess i (N,)."""
        (H, W), box = shape, pick(guesses.box, i)
        far, sd_at, sd_far = pick(guesses.measured, i).unbind(-1)
        at = (box[:, :2] - .5) * box.new_tensor([1, H / W]) * 2 * EDGE
        # The nearer the bird, the larger it looks; the network learns how far off that is.
        far = RANGE * within(far - (box[:, 2].detach().clamp(min=1e-3) / BIRD).log(), 1.5).exp()
        sd_at = 2 * EDGE / VISIBLE["width"] * within(sd_at, 3).exp()     # starts at one pixel
        return at, far, torch.stack([sd_at, sd_at, FAR_SD * within(sd_far, 3).exp()], -1)

    def predict(self, batch):
        """A DataLoader batch -> Detections. Of what was observed, uses the images, which were lost, and the poses."""
        image = self._put(batch["image"]).movedim(-1, 2) / 255
        B, T, _, H, W = image.shape
        layers = self.net(image.flatten(0, 1))
        last = layers[-1]
        best = last.score.argmax(-1)
        at, far, sd = self.read(last, best, (H, W))
        split = lambda q: q.unflatten(0, (B, T))
        confidence = split(pick(last.score, best).sigmoid()) * self._put(batch["delivered"])
        box = corners(pick(last.box, best)) * at.new_tensor([W, H, W, H]) - .5
        return Detections(*place(batch, split(at), split(far), split(sd), confidence), confidence, split(box),
                          split(torch.stack([far, sd[:, 2]], -1)), layers)

    def truth(self, batch):
        H, W = batch["image"].shape[2:4]
        x0, y0, x1, y1 = (self._put(batch["box"]).flatten(0, 1) / self._put([W, H, W, H])).unbind(-1)
        far = np.einsum("btj,btj->bt", batch["camera_rotation"][..., 2], batch["position"] - batch["camera_position"])
        seen = batch["delivered"] & batch["has_box"] & (batch["visibility"] >= HIDDEN)
        return Truth(torch.as_tensor(seen, device=self.device).flatten(),
                     torch.stack([(x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0], -1),
                     self._put(far).flatten(), (H, W))

    def extra_losses(self, batch, found):
        """Averages over the layers, so that models with more of them do not count the distance for less."""
        truth, delivered = self.truth(batch), self._put(batch["delivered"]).flatten()
        scores, boxes = [], []
        for guesses in found.layers:
            i, score, box = self.compare(guesses, truth, delivered)
            scores.append(score)
            boxes.append(box)
        _, far, sd = self.read(guesses, i, truth.shape)     # the last layer
        off = .5 * ((truth.far - far) / sd[:, 2]).square() + (sd[:, 2] / FAR_SD).log()     # as in model0
        return dict(detection_loss=sum(scores) / len(scores), box_loss=sum(boxes) / len(boxes),
                    distance_loss=mean(off, truth.seen))

    def compare(self, guesses, truth, delivered):
        """Index (N,) of the guess that answers for the bird, and the losses on the scores and on the boxes. Images
        that were lost (delivered (N,) is 0) must not count."""
        with torch.no_grad():
            cost = self.score_cost(guesses.score) + self.box_cost(guesses.box, truth.box[:, None])
            i = cost.argmin(-1)
        chosen = pick(guesses.box, i)
        target = F.one_hot(i, guesses.score.shape[1]) * truth.seen[:, None]
        return (i, self.score_loss(guesses.score, target, overlap(chosen, truth.box)[0].detach(), delivered),
                mean(self.box_cost(chosen, truth.box), truth.seen))

    @staticmethod
    def box_cost(box, true):
        return L1_WEIGHT * (box - true).abs().sum(-1) + IOU_WEIGHT * (1 - overlap(box, true)[1])

    def score_cost(self, score):
        """(N, Q) -> (N, Q): how little each guess claims to be the bird, for matching."""
        raise NotImplementedError

    def score_loss(self, score, target, iou, delivered):
        """score, target (N, Q); iou (N,): how well the matched guess fits -> loss."""
        raise NotImplementedError

