"""Detect, then track, trained together.

A CNN finds the bird in each image and says how sure it is. A Kalman filter joins those detections into a 3D track and
carries it through frames where the bird is hidden or lost. The filter is differentiable, so the criterion on its track
also trains the detector and the filter's own noise settings, while the detection losses train the detector directly.
"""
from dataclasses import dataclass
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from ...evaluate import HIDDEN
from ...scenarios import VISIBLE
from ..base import PredictionBatch, PredictionModel

EDGE = float(np.tan(np.radians(VISIBLE["fov"]) / 2))    # slope of the ray at the left and right edges of the image
CORNER = EDGE ** 2 * (1 + (VISIBLE["height"] / VISIBLE["width"]) ** 2)      # squared slope at the image corner
RANGE = 800.                                            # metres; flights are 500 m to 1 km away
WINDOW = 2                                              # cells around the peak that make up one detection
FAR_SD = 200.                                           # metres; error of an untrained guess at the distance
BOX_WEIGHT = .1
GATE = 3.                                               # sd; detections further than this from the track count for less


@dataclass(frozen=True, eq=False)
class Track(PredictionBatch):
    """Where the bird is in the world, and the detections that was worked out from."""
    heat: object        # (B, T, 1 + h*w) log probability that the bird is not visible, then that it is in each cell
    sizes: object       # (B, T, h*w, 2) log of box width and height as a fraction of the image width, for each cell
    grid: object        # (h*w, 2) slope (right, down) at which each cell is seen, see bend
    confidence: object  # (B, T) 0 to 1: probability that the bird is visible where it was detected
    box: object         # (B, T, 4) [x0, y0, x1, y1] in pixels, centred on the detection
    far: object         # (B, T, 2) distance along the camera axis judged from that frame alone, and its sd, metres


def bend(slope):
    """Slope (..., 2) of a ray -> slope at which the lens shows it. The bird can be anywhere in the image, and lens
    distortion moves it by over a pixel towards the edges."""
    return slope * (1 + VISIBLE["k1"] * slope.square().sum(-1, keepdim=True) / CORNER)


def unbend(seen):
    """Inverse of bend."""
    slope = seen
    for _ in range(4):
        slope = seen / (1 + VISIBLE["k1"] * slope.square().sum(-1, keepdim=True) / CORNER)
    return slope


def within(x, most):
    """Smoothly between -most and most. A hard clamp has no gradient outside, so a value pushed there would stay."""
    return most * torch.tanh(x / most)


class Detector(nn.Module):
    def __init__(self, width=32):
        super().__init__()
        layers, last = [], 3
        # sees 63 pixels across: the nearest birds are 50 wide
        for w, stride, apart in ((width // 2, 2, 1), (width, 2, 1), (width, 1, 1), (width, 1, 2), (width, 1, 4)):
            layers += [nn.Conv2d(last, w, 3, stride, apart, apart), nn.GroupNorm(4, w), nn.ReLU()]
            last = w
        self.features = nn.Sequential(*layers)
        self.where = nn.Conv2d(width, 1, 1)
        self.size = nn.Conv2d(width, 2, 1)
        self.measure = nn.Sequential(nn.Linear(width + 3, 64), nn.ReLU(), nn.Linear(64, 3))
        nn.init.constant_(self.where.bias, -9.)                         # about even odds of no bird in the image
        nn.init.constant_(self.size.bias, float(np.log(12 / 480)))      # a typical bird
        nn.init.zeros_(self.measure[-1].weight)
        nn.init.zeros_(self.measure[-1].bias)

    def forward(self, image):
        """Image (N, 3, H, W) in 0 to 1 -> per frame: heat, sizes and grid as in Track; at (N, 2), the slope at
        which the bird is seen, see bend; size (N, 2); confidence (N,); far (N,) metres; and sd (N, 3) of at and far."""
        H, W = image.shape[-2:]
        f = self.features(image - .5)
        h, w = f.shape[-2:]
        # cell centres: a stride-4 stack of padded 3x3 convolutions looks at pixels 0, 4, 8, ...
        x = (torch.arange(w, device=f.device) * 4 - (W - 1) / 2) * 2 * EDGE / W
        y = (torch.arange(h, device=f.device) * 4 - (H - 1) / 2) * 2 * EDGE / W
        grid = torch.stack([x.repeat(h), y.repeat_interleave(w)], -1)
        heat = F.pad(self.where(f).flatten(1), (1, 0)).log_softmax(-1)
        sizes = self.size(f).flatten(2).mT

        # Only cells around the peak count, so a second candidate elsewhere lowers the confidence, not the accuracy.
        cells = heat[:, 1:].exp()
        peak = cells.argmax(-1)
        i = torch.arange(h * w, device=f.device)
        near = ((i // w - peak[:, None] // w).abs() <= WINDOW) & ((i % w - peak[:, None] % w).abs() <= WINDOW)
        cells = cells * near
        confidence = cells.sum(-1)
        cells = cells / confidence[:, None].clamp(min=1e-12)
        at = cells @ grid
        # What the track teaches the detector counts only as much as the detection is sure: from a wrong place in the
        # image it would teach nonsense, and drown the detection loss early on.
        c = confidence.detach()[:, None]
        sure = lambda q: c * q + (1 - c) * q.detach()
        read = lambda m: sure((cells[:, None] @ m)[:, 0])
        at, size = sure(at), read(sizes)
        scale = torch.full_like(size[:, :1], float(np.log(W / VISIBLE["width"])))  # how sharply the bird is resolved
        far, sd_at, sd_far = self.measure(torch.cat([read(f.flatten(2).mT), size + 4, scale], -1)).unbind(-1)
        far = RANGE * within(far, 1.5).exp()
        sd_at = 2 * EDGE / 480 * within(sd_at, 3).exp()           # starts at one pixel
        sd_far = FAR_SD * within(sd_far, 3).exp()
        return heat, sizes, grid, at, size, confidence, far, torch.stack([sd_at, sd_at, sd_far], -1)


class KalmanFilter(nn.Module):
    """Extended Kalman filter: constant velocity in the world, disturbed by random acceleration, and seen as the slope
    of a ray and a distance. State: position and velocity, metres.

    Runs in float64 on the CPU: the variance along the line of sight is about 10^7 times that across it, too much for
    float32, and Apple GPUs have nothing else.
    """

    def __init__(self):
        super().__init__()
        log = lambda *v: nn.Parameter(torch.tensor(v).log())
        self.at = log(6e-3)                 # before the first detection the bird is this close to the camera axis,
        self.far = log(250.)                # this close to RANGE,
        self.speed = log(10., 10., 1.)      # and this fast: sd to the east, north and up
        self.jolt = log(5., 5., 1.)         # change of velocity over one second, sd

    def forward(self, at, far, sd, confidence, delivered, time, eye, rotation):
        """Detections (B, T, ...) -> filtered position (B, T, 3) and lower-triangular factor of its covariance.
        Each uses the frames up to its own only."""
        at, far, sd, confidence, delivered, time, eye, rotation = (
            q.to("cpu").double() for q in (at, far, sd, confidence, delivered, time, eye, rotation))
        prior, speed, jolt = (p.to("cpu").double().exp() for p in (
            torch.cat([self.at + np.log(RANGE), self.at + np.log(RANGE), self.far]), self.speed, self.jolt))
        B, T = far.shape
        I3, I6 = torch.eye(3).double(), torch.eye(6).double()
        drift = torch.kron(torch.tensor([[0., 1], [0, 0]]).double(), I3)    # velocity -> change of position
        z = torch.cat([at, far[..., None]], -1)
        # An unsure detection hardly moves the track. Only the detection loss trains the confidence: at first the track
        # does best without the detector's guesses, and would teach it to stay silent.
        variance = (sd / confidence.detach().clamp(min=1e-4)[..., None]).square()

        x = torch.cat([eye[:, 0] + RANGE * rotation[:, 0, :, 2], torch.zeros(B, 3).double()], -1)
        spread = rotation[:, 0] * prior
        P = I6[:, :3] @ (spread @ spread.mT) @ I6[:3] + I6[:, 3:] @ torch.diag(speed.square()) @ I6[3:]

        positions, factors = [], []
        for t in range(T):
            if t:
                dt = (time[:, t] - time[:, t - 1])[:, None, None]
                move = I6 + dt * drift
                q = torch.cat([torch.cat([dt ** 3 / 3, dt ** 2 / 2], -1), torch.cat([dt ** 2 / 2, dt], -1)], -2)
                x = (move @ x[..., None])[..., 0]
                P = move @ P @ move.mT + torch.stack([torch.kron(k, torch.diag(jolt.square())) for k in q])
            # Linear around the predicted ray, not the detected one: rays that disagree would only meet at the camera.
            # Slopes are multiplied by the predicted distance, so every row is in metres.
            right, down, ahead = (rotation[:, t].mT @ (x[:, :3] - eye[:, t])[..., None])[..., 0].unbind(-1)
            ahead = ahead.clamp(min=100.)
            unit = torch.stack([ahead, ahead, torch.ones_like(ahead)], -1)
            slope = torch.stack([right / ahead, down / ahead], -1)
            miss = (z[:, t] - torch.cat([slope, ahead[:, None]], -1)) * unit
            axes = rotation[:, t].mT
            H = torch.cat([axes[:, :2] - slope[..., None] * axes[:, 2:], axes[:, 2:]], 1) @ I6[:3]
            noise = torch.diag_embed(variance[:, t] * unit.square())
            S = H @ P @ H.mT + noise
            # A detection far off the track is not trusted as much as it claims.
            off = torch.linalg.solve_triangular(torch.linalg.cholesky(S), miss[..., None], upper=False)
            noise = noise * (off.square().sum(1, keepdim=True) / GATE ** 2).clamp(min=1.)
            S = H @ P @ H.mT + noise
            K = torch.cholesky_solve(H @ P, torch.linalg.cholesky(S)).mT * delivered[:, t, None, None]
            x = x + (K @ miss[..., None])[..., 0]
            keep = I6 - K @ H
            P = keep @ P @ keep.mT + K @ noise @ K.mT               # Joseph form: stays positive definite
            P = (P + P.mT) / 2
            positions.append(x[:, :3])
            factors.append(torch.linalg.cholesky(P[:, :3, :3]))
        return torch.stack(positions, 1), torch.stack(factors, 1)


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.detector, self.filter = Detector(), KalmanFilter()


class Model0(PredictionModel):
    network = Net

    def __init__(self, device="cpu"):
        self.device = device
        self.net = self.network().to(self.device)

    def _put(self, value):
        return torch.as_tensor(value, device=self.device).float()

    def detect(self, batch):
        """The detection phase, on each frame by itself. A DataLoader batch -> at, far and sd as in Detector, but
        (B, T, ...), and the fields of Track that describe the detections."""
        image = self._put(batch["image"]).movedim(-1, 2) / 255
        B, T, _, H, W = image.shape
        heat, sizes, grid, at, size, confidence, far, sd = self.net.detector(image.flatten(0, 1))
        split = lambda q: q.unflatten(0, (B, T))
        centre = at * W / 2 / EDGE + at.new_tensor([(W - 1) / 2, (H - 1) / 2])
        half = size.exp() * W / 2
        return split(at), split(far), split(sd), dict(
            heat=split(heat), sizes=split(sizes), grid=grid,
            confidence=split(confidence) * self._put(batch["delivered"]),
            box=split(torch.cat([centre - half, centre + half], -1)),
            far=split(torch.stack([far, sd[:, 2]], -1)))

    def predict(self, batch):
        """A DataLoader batch -> Track. Uses the images, their times, which were lost, and the camera poses."""
        at, far, sd, detections = self.detect(batch)
        position, factor = self.net.filter(unbend(at), far, sd, detections["confidence"], *(
            torch.as_tensor(batch[k]) for k in ("delivered", "time", "camera_position", "camera_rotation")))
        return Track(position, factor, **detections)

    def extra_losses(self, batch, track):
        """Trains the detector on where the bird is in each image, whether it can be seen, how big it is and how far."""
        q = np.einsum("btji,btj->bti", batch["camera_rotation"], batch["position"] - batch["camera_position"])
        at = bend(self._put(q[..., :2] / q[..., 2:]))
        delivered = self._put(batch["delivered"]).bool()
        step = track.grid[1, 0] - track.grid[0, 0]
        # shared between the four cells around the bird, so that their weighted mean is exactly where it is
        cells = (1 - (track.grid - at[..., None, :]).abs() / step).clamp(min=0).prod(-1)
        seen = delivered & self._put(batch["has_box"]).bool() & (self._put(batch["visibility"]) >= HIDDEN) \
            & (cells.sum(-1) > .99)                                 # less at the edge of the image
        target = torch.cat([(~seen)[..., None].float(), cells * seen[..., None]], -1)
        found = -(target * track.heat).sum(-1)

        x0, y0, x1, y1 = self._put(batch["box"]).unbind(-1)
        true = (torch.stack([x1 - x0, y1 - y0], -1).clamp(min=1) / batch["image"].shape[3]).log()
        size = (cells[..., None, :] @ track.sizes)[..., 0, :]
        wrong = F.smooth_l1_loss(size, true, reduction="none").sum(-1)
        far, sd = track.far.unbind(-1)
        off = .5 * ((self._put(q[..., 2]) - far) / sd).square() + (sd / FAR_SD).log()       # as nll, for one frame
        mean = lambda loss, rows: (loss * rows).sum() / rows.sum().clamp(min=1)
        return dict(detection_loss=mean(found, delivered), box_loss=BOX_WEIGHT * mean(wrong, seen),
                    distance_loss=mean(off, seen))

