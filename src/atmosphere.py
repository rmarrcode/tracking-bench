"""Path effects between scene and lens: extinction, path radiance and optical turbulence."""
import cv2
import numpy as np
from .util import noise_tile, rng, wrap_sample

MAX_RANGE = 3000.0  # turbulence and haze path cap for sky pixels


def haze(radiance, rng_m, beta, airlight):
    """Beer-Lambert attenuation plus in-scattered (visible) or emitted (LWIR) path radiance."""
    tau = np.exp(-beta * np.minimum(rng_m, 5 * MAX_RANGE)).astype(np.float32)
    if radiance.ndim == 3:
        tau = tau[..., None]
    return radiance * tau + airlight * (1 - tau)


def tilt_sigma(cn2, L, D):
    """One-axis angle-of-arrival standard deviation [rad], plane wave, aperture D."""
    return np.sqrt(2.91 * cn2 * L * D ** (-1 / 3))


def blur_sigma(cn2, L, D, lam):
    """Short-exposure seeing blur [rad, Gaussian sigma]. Tilt is removed: the warp supplies it."""
    k = 2 * np.pi / lam
    r0 = np.maximum(0.423 * k**2 * cn2 * L, 1e-30) ** (-3 / 5)
    long_exp = 0.98 * lam / r0 / 2.355
    return np.sqrt(np.maximum(long_exp**2 - tilt_sigma(cn2, L, D) ** 2, 0))


class Turbulence:
    """Shimmer as a drifting, boiling tilt field scaled by path length, plus range-dependent blur."""

    def __init__(self, cam, env, lam, seed, name, corr_px=10):
        self.cam, self.env, self.lam = cam, env, lam
        g = rng(seed, "turb_" + name)
        self.corr = corr_px
        self.screens = [[noise_tile(g, 256, 3.0) for _ in range(2)] for _ in range(2)]  # [layer][axis]

    def field(self, t, range_m):
        """Apparent pixel displacement (H, W, 2) at time t."""
        h, w = range_m.shape
        L = np.minimum(range_m, MAX_RANGE)
        amp = tilt_sigma(self.env.cn2, L, self.cam.aperture_m) / self.cam.ifov
        drift = self.env.wind / np.maximum(np.median(L) / 2, 1) / self.cam.ifov  # px/s at mid-path
        x, y = np.meshgrid(np.arange(w), np.arange(h))
        s = 5.0 / self.corr
        out = np.zeros((h, w, 2), np.float32)
        for i, (sx, sy) in enumerate(((1.0, .15), (-.35, -.4))):  # counter-moving layers make it boil
            u, v = ((x - sx * drift * t) * s).ravel(), ((y - sy * drift * t) * s).ravel()
            for a in range(2):
                out[..., a] += wrap_sample(self.screens[i][a], u, v).reshape(h, w)
        return out * (amp / np.sqrt(2)).astype(np.float32)[..., None]

    def warp(self, img, disp):
        h, w = disp.shape[:2]
        x, y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
        return cv2.remap(img, x - disp[..., 0], y - disp[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

    def blur_px(self, range_m):
        L = np.minimum(range_m, MAX_RANGE)
        return blur_sigma(self.env.cn2, L, self.cam.aperture_m, self.lam) / self.cam.ifov


def variable_blur(img, sigma_map, extra=0.0):
    """Range-dependent Gaussian blur by blending a small stack. `extra` adds in quadrature."""
    s = np.sqrt(sigma_map ** 2 + extra ** 2)
    lo, hi = float(s.min()), float(s.max())
    if hi < .05:
        return img
    if hi - lo < .15:
        return cv2.GaussianBlur(img, (0, 0), max(s.mean(), .05), borderType=cv2.BORDER_REFLECT)
    levels = np.linspace(lo, hi, 4)
    stack = [img if q < .05 else cv2.GaussianBlur(img, (0, 0), q, borderType=cv2.BORDER_REFLECT) for q in levels]
    pos = (s - lo) / (hi - lo) * 3
    out = np.zeros_like(img)
    for i, q in enumerate(stack):
        wt = np.clip(1 - np.abs(pos - i), 0, 1).astype(np.float32)
        out += q * (wt[..., None] if img.ndim == 3 else wt)
    return out
