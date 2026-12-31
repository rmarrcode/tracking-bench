"""Passive sensors. Neither emits anything: both only integrate light that reaches the lens.

VisibleCamera   silicon CMOS, rolling shutter, Bayer mosaic, 12-bit ADC, simple ISP
ThermalCamera   uncooled 8-14 um microbolometer, thermal lag, drifting fixed pattern, shutter NUC

Any artifact named in ARTIFACTS can be switched off on its own, for ablation.
"""
import os
from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np
from . import render
from .atmosphere import Turbulence, haze, variable_blur
from .util import blur, noise_tile, rng

ARTIFACTS = ("rolling_shutter", "motion_blur", "haze", "turbulence", "optics", "noise", "fixed_pattern",
             "defects", "auto_exposure", "isp", "thermal_lag", "nuc", "drops")

PHOTONS_PER_LUX = 4.1e15   # photons / s / m^2 per lux near 555 nm
VIS_LAMBDA, IR_LAMBDA = 0.55e-6, 10e-6


# Sub-exposure samples are independent, so they render in threads; the sum order is fixed.
_pool = ThreadPoolExecutor(int(os.environ.get("P1SIM_THREADS", min(4, os.cpu_count() or 1))))


class Sensor:
    kind = ""

    def __init__(self, world, cam, cfg, artifacts, seed, fps, name=None):
        self.name = name or self.kind  # also names the random streams, so two cameras get independent noise
        self.world, self.cam, self.cfg, self.on = world, cam, cfg, artifacts
        self.seed, self.fps = seed, fps
        self.line = cfg["readout_ms"] * 1e-3 / cam.h if "rolling_shutter" in artifacts else 0.0
        self.turb = Turbulence(cam, world.env, self.lam, seed, self.name)
        self.shape = (cam.h, cam.w)

    def gen(self, what, *idx):
        return rng(self.seed, f"{self.name}/{what}", *idx)

    def row_time(self, t0, v):
        """Mid-integration time of image row v for a frame starting at t0."""
        return t0 + np.asarray(v, float) * self.line + self.mid_offset

    def truth_pass(self, t0):
        rows = self.row_time(t0, np.arange(self.cam.h))
        return render.trace(self.world, self.cam, rows)

    def _integrate(self, times):
        """Mean radiance over sub-exposures, each also offset within the pixel for antialiasing."""
        n = len(times)

        def one(k):
            jit = ((k + .5) / n - .5, ((k * 0.618034 + .5) % 1) - .5)
            return self._scene(render.trace(self.world, self.cam, times[k], jit))

        return sum(_pool.map(one, range(n))) / n

    def displacement(self, t, g):
        if "turbulence" not in self.on or self.world.env.cn2 <= 0:
            return None
        return self.turb.field(t, render.slant_range(g))

    def _path_optics(self, img, disp, g, sigma):
        """Turbulent warp, turbulent blur and lens PSF, in linear radiance."""
        if disp is not None:
            img = self.turb.warp(img, disp)
            tb = self.turb.blur_px(render.slant_range(g))
        else:
            tb = np.zeros(self.shape)
        return variable_blur(img, tb, sigma if "optics" in self.on else 0.0)

    def _radial(self):
        c = self.cam
        x, y = np.meshgrid(np.arange(c.w) - c.cx, np.arange(c.h) - c.cy)
        return np.hypot(x, y)

    def airy_sigma(self):
        return 0.42 * self.lam * self.cam.fnum / self.cam.pitch  # Gaussian fit to the Airy core, px


class VisibleCamera(Sensor):
    kind, lam = "visible", VIS_LAMBDA

    def __init__(self, *a):
        super().__init__(*a)
        c, h, w = self.cfg, *self.shape
        r = self._radial()
        cos4 = np.cos(np.arctan(r / self.cam.f)) ** 4
        self.vignette = (cos4 * (1 - c["mech_vignette"] * (r / r.max()) ** 4)).astype(np.float32)
        g = self.gen("dust")
        dust = np.ones(self.shape, np.float32)
        for _ in range(c["dust_spots"]):
            cv2.circle(dust, (int(g.integers(w)), int(g.integers(h))), int(g.integers(3, 8)),
                       float(1 - g.uniform(.03, .12)), -1)
        self.dust = blur(dust, 1.5)
        g = self.gen("fpn")
        self.prnu = 1 + c["prnu"] * g.standard_normal(self.shape)
        self.dsnu = c["dsnu_e"] * g.standard_normal(self.shape)
        self.col = c["col_fpn_e"] * g.standard_normal((1, w))
        g = self.gen("defects")
        self.hot = np.zeros(self.shape)
        n = int(c["hot_ppm"] * 1e-6 * h * w)
        self.hot.flat[g.choice(h * w, n, False)] = g.lognormal(np.log(c["hot_e_per_s"]), 1.2, n)
        self.rts = np.zeros(self.shape)  # random-telegraph pixels: blink between two levels
        n = int(c["rts_ppm"] * 1e-6 * h * w)
        self.rts.flat[g.choice(h * w, n, False)] = g.uniform(10, 40, n)
        self.qe = np.array(c["qe"])
        light = world_white(self.world.env)
        self.wb = (light[1] * self.qe[1]) / (light * self.qe)
        yy, xx = np.mgrid[:h, :w]
        self.bayer = np.where((yy % 2 == 0) & (xx % 2 == 0), 0, np.where((yy % 2) & (xx % 2), 2, 1))  # RGGB
        self.gain = 1.0
        self.te = 1e-4
        self._converge(self._meter_first())

    @property
    def mid_offset(self):
        return self.te / 2

    def _rate(self, exitance):
        """Lens image illuminance -> photoelectrons per second per pixel."""
        c = self.cfg
        lux = exitance * c["transmission"] / (4 * self.cam.fnum ** 2)
        return lux * PHOTONS_PER_LUX * self.cam.pitch ** 2 * self.qe

    def _scene(self, g):
        img = render.shade_visible(self.world, g, self.cam)
        if "haze" in self.on:
            img = haze(img, render.slant_range(g), 3.912 / self.world.env.visibility_m,
                       render.horizon_rgb(self.world).astype(np.float32))
        return img

    def _meter_first(self):
        return self._meter(self._rate(self._scene(self.truth_pass(0.0))))

    def _meter(self, rate):
        """Centre-weighted mean of the green channel, e-/s, with highlights clipped as a real meter sees them."""
        h, w = self.shape
        g = rate[..., 1]
        g = np.minimum(g, 4 * np.median(g))
        return .5 * g.mean() + .5 * g[h//4:3*h//4, w//4:3*w//4].mean()

    def _converge(self, rate):
        c = self.cfg
        self._expose(c["ae_target"] * c["full_well_e"] / rate)
        self.ev = np.log(self.te * self.gain * self.nd)

    def _expose(self, need):
        """Split the wanted exposure x gain (s) into shutter time, gain and, if both are at their least, a grey filter."""
        c = self.cfg
        least = min(c["min_exposure_ms"] * 1e-3, 1 / self.fps)
        self.te = float(np.clip(need / c["min_gain"], least, max(least, c["max_exposure_ms"] * 1e-3)))
        self.gain = float(np.clip(need / self.te, c["min_gain"], max(c["min_gain"], c["max_gain"])))
        self.nd = float(min(1., need / (self.te * self.gain))) if self.gain == c["min_gain"] else 1.

    def capture(self, i, t0):
        c, on, te, gain, nd = self.cfg, self.on, self.te, self.gain, self.nd
        g0 = self.truth_pass(t0)
        rows = t0 + np.arange(self.cam.h) * self.line
        n = c["samples"]
        j = self.gen("aa", i)
        us = (np.arange(n) + j.uniform(size=n)) / n if "motion_blur" in on else np.full(n, .5)
        img = self._integrate([rows + u * te for u in us]).astype(np.float32)
        disp = self.displacement(t0 + te / 2, g0)
        img = self._path_optics(img, disp, g0, np.hypot(self.airy_sigma(), c["defocus_px"]))
        if "optics" in on:
            img = self._lens(img)
        rate = self._rate(img)

        e = np.take_along_axis(rate, self.bayer[..., None], 2)[..., 0] * te * nd
        if "fixed_pattern" in on:
            e = e * self.prnu
        e = e + c["dark_e_per_s"] * te
        if "defects" in on:
            e = e + self.hot * te
        if "noise" in on:
            e = self.gen("shot", i).poisson(np.clip(e, 0, 1e7)).astype(float)
        e = np.minimum(e, c["full_well_e"])
        if "noise" in on:
            q = self.gen("read", i)
            read = np.hypot(c["read_noise_e"], c["adc_noise_e"] / gain)
            e = e + read * q.standard_normal(self.shape) + c["row_noise_e"] * q.standard_normal((self.cam.h, 1))
        if "fixed_pattern" in on:
            e = e + self.dsnu + self.col
        if "defects" in on:
            e = e + self.rts * (self.gen("rts", i).uniform(size=self.shape) < .5)
        full = 2 ** c["bits"] - 1
        dn = c["black_dn"] + e * gain * (full - c["black_dn"]) / c["full_well_e"]
        raw = np.clip(np.rint(dn), 0, full).astype(np.uint16)

        meta = dict(exposure_s=te, gain=gain)
        if "auto_exposure" in on:  # reacts to the previous frame, so lighting changes overshoot
            target = np.log(c["ae_target"] * c["full_well_e"] / self._meter(rate))
            self.ev += c["ae_speed"] * (target - self.ev)
            self._expose(np.exp(self.ev))
        return dict(image=self._isp(raw), raw=raw, meta=meta, truth=g0, disp=disp, te=te)

    def _lens(self, img):
        c, cam = self.cfg, self.cam
        x, y = np.meshgrid(np.arange(cam.w, dtype=np.float32), np.arange(cam.h, dtype=np.float32))
        out = img.copy()
        for ch, s in ((0, 1 + c["lateral_ca"]), (2, 1 - c["lateral_ca"])):  # lateral chromatic aberration
            s = np.float32(s)
            out[..., ch] = cv2.remap(img[..., ch], (x - cam.cx) * s + cam.cx, (y - cam.cy) * s + cam.cy,
                                     cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        small = cv2.resize(out, None, fx=1/8, fy=1/8, interpolation=cv2.INTER_AREA)
        veil = cv2.resize(blur(small, cam.w / 8 / 5), (cam.w, cam.h), interpolation=cv2.INTER_LINEAR)
        out = (1 - c["veiling_glare"]) * out + c["veiling_glare"] * veil
        return out * (self.vignette * self.dust)[..., None]

    def _isp(self, raw):
        """Black level, demosaic, white balance, tone curve, then optional sharpening and JPEG."""
        c = self.cfg
        full = 2 ** c["bits"] - 1
        lin = np.clip(raw.astype(np.float32) - c["black_dn"], 0, None) / (full - c["black_dn"])
        if "isp" not in self.on:
            bgr = demosaic(lin)
        else:
            med = cv2.medianBlur(lin, 5)  # cheap defect correction catches only the worst pixels
            lin = np.where(lin - med > .35, med, lin)
            bgr = demosaic(lin)
        bgr = np.clip(bgr * self.wb[::-1].astype(np.float32), 0, 1)
        y = np.where(bgr <= .0031308, 12.92 * bgr, 1.055 * np.maximum(bgr, 1e-9) ** (1 / 2.4) - .055)
        if "isp" in self.on:
            y = y + c["sharpen"] * (y - blur(y.astype(np.float32), 1.0))
        img = np.clip(np.rint(y * 255), 0, 255).astype(np.uint8)
        if "isp" in self.on:
            ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, c["jpeg_quality"]])
            img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        return img


def demosaic(lin):
    """Bilinear RGGB demosaic by normalised convolution. Returns BGR."""
    h, w = lin.shape
    k = np.array([[.25, .5, .25], [.5, 1, .5], [.25, .5, .25]], np.float32)
    yy, xx = np.mgrid[:h, :w]
    masks = [(yy % 2 == 1) & (xx % 2 == 1), (yy + xx) % 2 == 1, (yy % 2 == 0) & (xx % 2 == 0)]
    out = []
    for m in masks:
        m = m.astype(np.float32)
        num = cv2.filter2D(lin * m, -1, k, borderType=cv2.BORDER_REFLECT_101)
        out.append(num / cv2.filter2D(m, -1, k, borderType=cv2.BORDER_REFLECT_101))
    return np.stack(out, -1)


def world_white(env):
    sun = env.sun_lux * np.sin(np.radians(env.sun_el))
    return sun * np.array([1.06, 1, .88]) + env.sky_lux * np.array([.86, .98, 1.22])


# ---- LWIR ------------------------------------------------------------------------------------

_T = np.linspace(-90, 120, 2101)


def _band_radiance(tc):
    lam = np.linspace(8e-6, 14e-6, 121)
    T = np.asarray(tc)[:, None] + 273.15
    B = 2 * 6.62607e-34 * 2.99792e8**2 / lam**5 / np.expm1(0.01438777 / (lam * T))
    return ((B[:, 1:] + B[:, :-1]) / 2).sum(1) * (lam[1] - lam[0])  # W / m^2 / sr


_L = _band_radiance(_T)


def temp_to_radiance(tc):
    return np.interp(tc, _T, _L).astype(np.float32)


def radiance_to_temp(L):
    return np.interp(L, _L, _T).astype(np.float32)


class ThermalCamera(Sensor):
    kind, lam = "thermal", IR_LAMBDA
    mid_offset = 0.0

    def __init__(self, *a):
        super().__init__(*a)
        c, h, w = self.cfg, *self.shape
        self.dLdT = float(np.interp(27, (_T[1:] + _T[:-1]) / 2, np.diff(_L) / np.diff(_T)))
        g = self.gen("fpn")
        self.fpn = g.standard_normal(self.shape) * .6 + noise_tile(g, 512, 2.4)[:h, :w] * .5
        self.col = g.standard_normal((1, w)) * .8
        self.gain_err = 1 + c["gain_nonuniformity"] * g.standard_normal(self.shape)
        self.drift = noise_tile(g, 512, 2.0)[:h, :w] * .7 + g.standard_normal((1, w)) * .7
        r = self._radial()
        self.vig = np.cos(np.arctan(r / self.cam.f)) ** 4 * (1 - .12 * (r / r.max()) ** 2)
        self.narcissus = np.exp(-(r / (.22 * w)) ** 2)  # cold detector reflected back at the centre
        g = self.gen("defects")
        self.dead = np.zeros(self.shape, bool)
        self.dead.flat[g.choice(h * w, int(c["dead_ppm"] * 1e-6 * h * w), False)] = True
        self.dead_level = g.choice([-1., 1.], self.shape) * c["dead_offset_k"]
        self.state = None        # bolometer membrane signal, carries lag between frames
        self.last_nuc = -c["age_since_nuc_s"]
        self.frozen, self.freeze_left = None, 0
        self.agc = None

    def _scene(self, g):
        """Apparent band radiance at the lens."""
        e = self.world.env
        L = temp_to_radiance(render.shade_thermal(self.world, g, self.cam))
        is_sky = g["prim"] == -1
        L = np.where(is_sky, L, .96 * L + .04 * temp_to_radiance(np.array([e.sky_c]))[0])  # emissivity
        if "haze" in self.on:  # the sky temperature already includes its path
            L = np.where(is_sky, L, haze(L, render.slant_range(g), e.beta_lwir, temp_to_radiance(np.array([e.air_c]))[0]))
        return L.astype(np.float32)

    def capture(self, i, t0):
        c, on = self.cfg, self.on
        g0 = self.truth_pass(t0)
        rows = t0 + np.arange(self.cam.h) * self.line
        tau, T = c["time_constant_ms"] * 1e-3, 1 / self.fps
        lag = "thermal_lag" in on
        n = c["samples"]
        # The membrane forgets exponentially: draw sample ages from that decay within one frame.
        q = (np.arange(n) + .5) / n
        ages = -tau * np.log(1 - q * (1 - np.exp(-T / tau))) if lag else np.zeros(n)
        L = self._integrate([rows - age for age in ages]).astype(np.float32)
        disp = self.displacement(t0, g0)
        L = self._path_optics(L, disp, g0, np.hypot(self.airy_sigma(), c["defocus_px"]))
        if lag:
            keep = np.exp(-T / tau) if self.state is not None else 0
            self.state = L if self.state is None else keep * self.state + (1 - keep) * L
            L = self.state

        # Everything below is in kelvin-equivalent signal about a 27 C reference.
        housing = c["housing_c"] + c["housing_drift_k"] * np.sin(2 * np.pi * t0 / 90 + 1)
        S = (L - temp_to_radiance(np.array([27.]))[0]) / self.dLdT
        since = t0 - self.last_nuc
        if "optics" in on:  # shading by the warm housing, mostly removed by calibration
            S = S * (1 - c["shading_residual"] * (1 - self.vig)) - c["narcissus_k"] * self.narcissus
        if "fixed_pattern" in on:
            S = S * self.gain_err + c["fpn_k"] * (self.fpn + self.col)
            S = S + c["fpn_drift_k_per_s"] * since * self.drift
            S = S + (housing - c["housing_c"]) * .05 * (1 - self.vig)
        if "noise" in on:
            q = self.gen("noise", i)
            S = S + c["netd_k"] * (q.standard_normal(self.shape) + .35 * q.standard_normal((1, self.cam.w))
                                   + .25 * q.standard_normal((self.cam.h, 1)))
        if "defects" in on:
            S = np.where(self.dead, self.dead_level, S)
        raw = np.clip(np.rint(8192 + S / c["k_per_count"]), 0, 16383).astype(np.uint16)

        nuc = False
        if "nuc" in on:
            if self.freeze_left == 0 and since > c["nuc_interval_s"]:
                self.freeze_left = max(int(round(c["nuc_freeze_s"] * self.fps)), 1)
                self.frozen = self.last_raw if i else raw
            if self.freeze_left:  # shutter closed: the camera repeats its last good frame
                nuc, raw = True, self.frozen
                self.freeze_left -= 1
                if self.freeze_left == 0:
                    self.last_nuc = t0
        self.last_raw = raw
        return dict(image=self._agc(raw), raw=raw, meta=dict(nuc=nuc), truth=g0, disp=disp, te=0.0)

    def _agc(self, raw):
        """Percentile stretch with damped limits: a hot target visibly pumps the background."""
        x = raw.astype(np.float32)
        lo, hi = np.percentile(x, [1, 99.7])
        lims = np.array([lo, max(hi, lo + self.cfg["agc_min_span_k"] / self.cfg["k_per_count"])])
        self.agc = lims if self.agc is None else self.agc + .15 * (lims - self.agc)
        y = (x - self.agc[0]) / (self.agc[1] - self.agc[0])
        return np.clip(np.rint(y * 235 + 10), 0, 255).astype(np.uint8)


SENSORS = {"visible": VisibleCamera, "thermal": ThermalCamera}
