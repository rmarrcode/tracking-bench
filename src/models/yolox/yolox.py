"""YOLOX (Ge et al. 2021), small: a CNN in which every cell of three scales gives one box and a score, without anchors.

The convolutional counterpart to detr and rtdetr. In training, the cells near the bird whose boxes already fit best
answer for it (SimOTA). There is one kind of object, so there is one score in place of the original's two (object, and class).
Like the class score there, it is trained to be the overlap with the bird, so that the best box is also the surest.
"""
import torch
from torch import nn
from torch.nn import functional as F
from ..boxes import BIRD, RARE, Backbone, BoxModel, Guesses, Pyramid, cell_centres, conv, mean, mlp, overlap, start_at

WIDTH = 96
NEAR = 2.5          # cells: only those this close to the middle of the bird can answer for it
CANDIDATES = 10     # the sum of the best this many overlaps is the number of cells that do
BOX_WEIGHT = 5.


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = Backbone()
        self.narrow = nn.ModuleList(nn.Conv2d(w, WIDTH, 1) for w in self.backbone.widths)
        self.mix = Pyramid(WIDTH, len(self.narrow))
        # shared between the scales; what a cell sees and where the bird is are judged apart
        self.what = nn.Sequential(conv(WIDTH, WIDTH), conv(WIDTH, WIDTH))
        self.where = nn.Sequential(conv(WIDTH, WIDTH), conv(WIDTH, WIDTH))
        self.score, self.box = nn.Conv2d(WIDTH, 1, 1), nn.Conv2d(WIDTH, 4, 1)
        self.measure = mlp(WIDTH, 64, 3)
        nn.init.constant_(self.score.bias, RARE)
        start_at(self.box, 0.)
        start_at(self.measure[-1], 0.)

    def forward(self, image):
        H, W = image.shape[-2:]
        flat = lambda q: q.flatten(2).mT
        scores, boxes, measured, cells = [], [], [], []
        levels = self.mix([f(x) for f, x in zip(self.narrow, self.backbone(image))])
        for k, (x, stride) in enumerate(zip(levels, self.backbone.strides)):
            h, w = x.shape[-2:]
            what, where = self.what(x), self.where(x)
            shift, size = flat(self.box(where)).split(2, -1)
            centre = cell_centres(h, w, x.device)
            size = BIRD / 2 * 2 ** k * size.clamp(max=5).exp() * size.new_tensor([1, W / H])
            boxes.append(torch.cat([centre + shift / shift.new_tensor([w, h]), size], -1))
            scores.append(flat(self.score(what))[..., 0])
            measured.append(self.measure(flat(where).detach()))
            cells.append(torch.cat([centre * centre.new_tensor([W, H]), torch.full_like(centre[:, :1], stride)], -1))
        return [Guesses(torch.cat(scores, 1), torch.cat(boxes, 1), torch.cat(measured, 1), torch.cat(cells))]


class Yolox(BoxModel):
    network = Net

    def compare(self, guesses, truth, delivered):
        true = truth.box[:, None]
        iou = overlap(guesses.box, true)[0]
        with torch.no_grad():
            H, W = truth.shape
            away = (guesses.cells[:, :2] - true[..., :2] * true.new_tensor([W, H])).abs().amax(-1) / guesses.cells[:, 2]
            cost = F.softplus(-guesses.score) + 3 * -iou.clamp(min=1e-8).log() + 1e5 * (away > NEAR) + away
            fits = iou * (away <= NEAR)
            count = fits.topk(CANDIDATES, -1).values.sum(-1).int().clamp(min=1)
            order = cost.topk(CANDIDATES, -1, largest=False).indices
            use = torch.arange(CANDIDATES, device=order.device) < count[:, None]
            chosen = torch.zeros_like(cost).scatter(1, order, use.float()) * truth.seen[:, None]
        want = chosen * iou.detach()
        loss = F.binary_cross_entropy_with_logits(guesses.score, want, reduction="none") * delivered[:, None]
        # Tiny boxes often do not overlap the bird at first, and only the generalised IoU then says which way to go.
        wrong = 1 - overlap(guesses.box, true)[1]
        return order[:, 0], loss.sum() / chosen.sum().clamp(min=1), BOX_WEIGHT * mean(wrong, chosen)

