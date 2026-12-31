"""RT-DETR (Zhao et al. 2023), small. What it changes in DETR:

- Hybrid encoder: attention only within the coarsest features; convolutions mix the scales.
- The queries are not learned but start from the places in the image that score highest.
- Each query looks at a few points around its box at every scale, not at the whole image (deformable attention), and
  every decoder layer refines the box of the one before.
- The score is trained to be the overlap with the bird (varifocal loss), so that the best box is also the surest.

Left out: the extra denoising queries that the original uses in training only.
"""
import torch
from torch import nn
from torch.nn import functional as F
from ..boxes import (BIRD, RARE, Backbone, BoxModel, Guesses, Pyramid, cell_centres, conv, mlp, start_at,
                     wave_encoding)
from ..detr.detr import Encoder

WIDTH, HEADS, POINTS, QUERIES = 128, 8, 4, 30


def logit(x):
    return x.clamp(1e-4, 1 - 1e-4).logit()


class Deformable(nn.Module):
    """Each query reads POINTS places per head and scale, chosen by itself relative to its box, and weighs them."""

    def __init__(self, levels):
        super().__init__()
        self.levels = levels
        self.offset = nn.Linear(WIDTH, HEADS * levels * POINTS * 2)
        self.weight = nn.Linear(WIDTH, HEADS * levels * POINTS)
        self.value, self.out = nn.Conv2d(WIDTH, WIDTH, 1), nn.Linear(WIDTH, WIDTH)
        # at first each head looks in its own direction, each point further out
        angle = torch.arange(HEADS) * 2 * torch.pi / HEADS
        way = torch.stack([angle.cos(), angle.sin()], -1)[:, None, None] * (torch.arange(POINTS)[:, None] + 1) / POINTS
        start_at(self.offset, way.expand(HEADS, levels, POINTS, 2).flatten())
        start_at(self.weight, 0.)

    def forward(self, query, box, maps):
        """query (N, Q, WIDTH), box (N, Q, 4), maps: [(N, WIDTH, h, w)] -> (N, Q, WIDTH)."""
        N, Q, _ = query.shape
        shape = N, Q, HEADS, self.levels, POINTS
        at = box[:, :, None, None, None, :2] + self.offset(query).view(*shape, 2) * box[:, :, None, None, None, 2:]
        weight = self.weight(query).view(N, Q, HEADS, -1).softmax(-1).view(shape)
        total = 0
        for k, m in enumerate(maps):
            value = self.value(m).unflatten(1, (HEADS, -1)).flatten(0, 1)           # (N*HEADS, WIDTH/HEADS, h, w)
            places = at[:, :, :, k].transpose(1, 2).flatten(0, 1) * 2 - 1           # (N*HEADS, Q, POINTS, 2)
            read = F.grid_sample(value, places, align_corners=False)                # (N*HEADS, WIDTH/HEADS, Q, POINTS)
            total = total + (read * weight[:, :, :, k].transpose(1, 2).flatten(0, 1)[:, None]).sum(-1)
        return self.out(total.unflatten(0, (N, HEADS)).flatten(1, 2).mT)


class Decoder(nn.Module):
    def __init__(self, levels):
        super().__init__()
        self.confer = nn.MultiheadAttention(WIDTH, HEADS, batch_first=True)
        self.look = Deformable(levels)
        self.think = nn.Sequential(nn.Linear(WIDTH, 4 * WIDTH), nn.ReLU(), nn.Linear(4 * WIDTH, WIDTH))
        self.norms = nn.ModuleList(nn.LayerNorm(WIDTH) for _ in range(3))

    def forward(self, x, place, box, maps):
        y = self.norms[0](x)
        x = x + self.confer(y + place, y + place, y, need_weights=False)[0]
        x = x + self.look(self.norms[1](x) + place, box, maps)
        return x + self.think(self.norms[2](x))


class Net(nn.Module):
    def __init__(self, decoders=3):
        super().__init__()
        self.backbone = Backbone()
        levels = len(self.backbone.widths)
        self.narrow = nn.ModuleList(nn.Conv2d(w, WIDTH, 1) for w in self.backbone.widths)
        self.attend, self.mix = Encoder(), Pyramid(WIDTH, levels)
        self.smooth = conv(WIDTH, WIDTH)
        self.memory = nn.Sequential(nn.Linear(WIDTH, WIDTH), nn.LayerNorm(WIDTH))
        self.place = mlp(4, WIDTH, WIDTH)
        self.decoder = nn.ModuleList(Decoder(levels) for _ in range(decoders))
        self.norms = nn.ModuleList(nn.LayerNorm(WIDTH) for _ in range(decoders))
        # one head for choosing the queries, then one for each decoder layer
        self.score = nn.ModuleList(nn.Linear(WIDTH, 1) for _ in range(1 + decoders))
        self.refine = nn.ModuleList(mlp(WIDTH, WIDTH, WIDTH, 4) for _ in range(1 + decoders))
        self.measure = mlp(WIDTH, 64, 3)
        for score, refine in zip(self.score, self.refine):
            nn.init.constant_(score.bias, RARE)
            start_at(refine[-1], 0.)
        start_at(self.measure[-1], 0.)

    def encode(self, image):
        maps = [f(x) for f, x in zip(self.narrow, self.backbone(image))]
        h, w = maps[-1].shape[-2:]
        place = wave_encoding(cell_centres(h, w, image.device), WIDTH)
        maps[-1] = self.attend(maps[-1].flatten(2).mT, place).mT.unflatten(-1, (h, w))
        return [self.smooth(m) for m in self.mix(maps)]

    def forward(self, image):
        maps = self.encode(image)
        memory = self.memory(torch.cat([m.flatten(2).mT for m in maps], 1))
        anchors = []
        for k, m in enumerate(maps):        # a box the size of a small bird on each cell, larger on the coarser scales
            at = cell_centres(*m.shape[-2:], m.device)
            anchors.append(torch.cat([at, torch.full_like(at, BIRD / 2 * 2 ** k)], -1))
        anchors = logit(torch.cat(anchors))

        score = self.score[0](memory)[..., 0]
        best = score.topk(QUERIES, -1).indices
        take = lambda q: q.gather(1, best[..., None].expand(-1, -1, q.shape[-1]))
        chosen = take(memory)
        box = (take(anchors.expand(len(memory), -1, -1)) + self.refine[0](chosen)).sigmoid()
        out = [Guesses(score.gather(1, best), box)]
        x = chosen.detach()                 # as the original: the layers train the encoder through what they look at
        for layer, norm, score, refine in zip(self.decoder, self.norms, self.score[1:], self.refine[1:]):
            box = box.detach()              # each layer is trained on its own correction only
            x = layer(x, self.place(box), box, maps)
            y = norm(x)
            box = (logit(box) + refine(y)).sigmoid()
            out.append(Guesses(score(y)[..., 0], box, self.measure(y.detach())))
        return out


class Rtdetr(BoxModel):
    network = Net

    def score_cost(self, score):
        """Focal: of the matched guess, less what it would cost as background."""
        p = score.sigmoid()
        return 2 * (.25 * (1 - p) ** 2 * -F.logsigmoid(score) - .75 * p ** 2 * -F.logsigmoid(-score))

    def score_loss(self, score, target, iou, delivered):
        """Varifocal: the matched guess should score its overlap with the bird, the others 0; those that are already
        low hardly count."""
        want = target * iou[:, None]
        weight = torch.where(target > 0, want, .75 * score.detach().sigmoid() ** 2) * delivered[:, None]
        loss = F.binary_cross_entropy_with_logits(score, want, reduction="none")
        return (loss * weight).sum() / delivered.sum().clamp(min=1)

