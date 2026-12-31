import zlib
import cv2
import numpy as np


def rng(seed, name, *idx):
    """Independent named random stream. Switching one artifact off never shifts another's draws."""
    return np.random.default_rng([seed, zlib.crc32(name.encode()), *idx])


def normalize(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def noise_tile(gen, n=512, beta=1.6):
    """Tileable 1/f^beta noise, zero mean and unit variance."""
    fx, fy = np.fft.fftfreq(n), np.fft.rfftfreq(n)
    f = np.hypot(fx[:, None], fy[None, :])
    f[0, 0] = 1
    spec = np.fft.rfft2(gen.standard_normal((n, n))) * f ** (-beta / 2)
    spec[0, 0] = 0
    x = np.fft.irfft2(spec, s=(n, n))
    return (x / x.std()).astype(np.float32)


class Texture:
    """Mip-mapped tileable noise addressed in metres."""

    def __init__(self, gen, metres_per_texel, beta=1.6, n=512):
        self.scale = metres_per_texel
        self.mips = [noise_tile(gen, n, beta)]
        while self.mips[-1].shape[0] > 8:
            m = self.mips[-1]
            self.mips.append(cv2.resize(m, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA))

    def __call__(self, u, v, footprint):
        level = np.log2(np.maximum(footprint / self.scale, 1e-6))
        level = np.clip(np.rint(level), 0, len(self.mips) - 1).astype(int)
        level = np.broadcast_to(level, u.shape)
        out = np.empty(u.shape, np.float32)
        for k in np.unique(level):
            sel = level == k
            out[sel] = wrap_sample(self.mips[k], u[sel] / (self.scale * 2 ** k), v[sel] / (self.scale * 2 ** k))
        return out


def wrap_sample(img, x, y):
    """Bilinear lookup of a flat point list with wrap-around."""
    n = x.size
    if n == 0:
        return np.empty(0, np.float32)
    w = 1024
    pad = -n % w
    mx = np.pad(np.mod(x, img.shape[1]), (0, pad)).reshape(-1, w).astype(np.float32)
    my = np.pad(np.mod(y, img.shape[0]), (0, pad)).reshape(-1, w).astype(np.float32)
    return cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP).ravel()[:n]


def blur(img, sigma):
    if sigma < 0.05:
        return img
    return cv2.GaussianBlur(img, (0, 0), float(sigma), borderType=cv2.BORDER_REFLECT)
