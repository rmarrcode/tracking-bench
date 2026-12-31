"""DETR (Carion et al. 2020), small: a CNN, a transformer encoder over its features, and a decoder in which a few
learned queries each look at the whole image and give one box.

Unlike the original it works at stride 16 rather than 32, because the birds are about 12 pixels wide, and has fewer
layers and queries. It is known to learn slowly and to be weak on small objects, which rtdetr was made to fix.
"""
import torch
from torch import nn
from torch.nn import functional as F
from ..boxes import BIRD, Backbone, BoxModel, Guesses, cell_centres, mlp, start_at, wave_encoding

WIDTH, HEADS, QUERIES = 128, 8, 20
NO_BIRD = .1        # weight of the queries without a bird, which are nearly all of them


class Encoder(nn.Module):
    """Each place in the image looks at all others."""

    def __init__(self, width=WIDTH):
        super().__init__()
        self.attend = nn.MultiheadAttention(width, HEADS, batch_first=True)
        self.think = nn.Sequential(nn.Linear(width, 4 * width), nn.ReLU(), nn.Linear(4 * width, width))
        self.norms = nn.ModuleList(nn.LayerNorm(width) for _ in range(2))

    def forward(self, x, place):
        y = self.norms[0](x)
        x = x + self.attend(y + place, y + place, y, need_weights=False)[0]
        return x + self.think(self.norms[1](x))


class Decoder(nn.Module):
    """The queries look at each other, then at the image."""

    def __init__(self, width=WIDTH):
        super().__init__()
        self.confer = nn.MultiheadAttention(width, HEADS, batch_first=True)
        self.look = nn.MultiheadAttention(width, HEADS, batch_first=True)
        self.think = nn.Sequential(nn.Linear(width, 4 * width), nn.ReLU(), nn.Linear(4 * width, width))
        self.norms = nn.ModuleList(nn.LayerNorm(width) for _ in range(3))

    def forward(self, x, query, memory, place):
        y = self.norms[0](x)
        x = x + self.confer(y + query, y + query, y, need_weights=False)[0]
        x = x + self.look(self.norms[1](x) + query, memory + place, memory, need_weights=False)[0]
        return x + self.think(self.norms[2](x))


class Net(nn.Module):
    def __init__(self, encoders=3, decoders=3):
        super().__init__()
        self.backbone = Backbone(2)
        self.narrow = nn.Conv2d(self.backbone.widths[-1], WIDTH, 1)
        self.encoder = nn.ModuleList(Encoder() for _ in range(encoders))
        self.decoder = nn.ModuleList(Decoder() for _ in range(decoders))
        self.queries = nn.Parameter(torch.randn(QUERIES, WIDTH))
        self.norm_memory, self.norm = nn.LayerNorm(WIDTH), nn.LayerNorm(WIDTH)
        self.score = nn.Linear(WIDTH, 1)
        self.box = mlp(WIDTH, WIDTH, WIDTH, 4)
        self.measure = mlp(WIDTH, 64, 3)
        with torch.no_grad():       # boxes start with the size of a bird, anywhere in the image
            self.box[-1].bias[2:] = torch.tensor([BIRD, BIRD]).logit()
        start_at(self.measure[-1], 0.)

    def forward(self, image):
        x = self.narrow(self.backbone(image)[-1])
        place = wave_encoding(cell_centres(*x.shape[-2:], x.device), WIDTH)
        x = x.flatten(2).mT
        for layer in self.encoder:
            x = layer(x, place)
        memory = self.norm_memory(x)
        query = self.queries.expand(len(x), -1, -1)
        q, out = torch.zeros_like(query), []
        for layer in self.decoder:
            q = layer(q, query, memory, place)
            y = self.norm(q)
            out.append(Guesses(self.score(y)[..., 0], self.box(y).sigmoid(), self.measure(y.detach())))
        return out


class Detr(BoxModel):
    network = Net

    def score_cost(self, score):
        return -score.sigmoid()

    def score_loss(self, score, target, iou, delivered):
        """Cross-entropy. With one kind of object, bird or nothing is a single yes or no."""
        weight = torch.where(target > 0, 1., NO_BIRD) * delivered[:, None]
        loss = F.binary_cross_entropy_with_logits(score, target.float(), reduction="none")
        return (loss * weight).sum() / weight.sum().clamp(min=1e-6)

