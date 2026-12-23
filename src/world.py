"""World geometry. Everything except the ground plane is an ellipsoid, so ray hits are exact.

Axes: x east, y north, z up, metres. All poses are functions of time, evaluated on arrays of times.
"""
import numpy as np
from .util import Texture, normalize, rng


class Path:
    """Smooth trajectory through (t, x, y, z) waypoints."""

    def __init__(self, waypoints, rate=200):
        w = np.asarray(waypoints, float)
        self.t = np.arange(w[0, 0], w[-1, 0] + 1 / rate, 1 / rate)
        self.p = np.stack([_catmull(w[:, 0], w[:, k], self.t) for k in range(1, w.shape[1])], -1)
        self.v = np.gradient(self.p, self.t, axis=0)
        self.dist = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(self.p, axis=0), axis=1))])
        if self.p.shape[1] == 3:
            heading = np.arctan2(self.v[:, 1], self.v[:, 0])
            moving = np.linalg.norm(self.v[:, :2], axis=1) > 0.05
            if moving.any():  # hold the last heading through stops
                idx = np.maximum.accumulate(np.where(moving, np.arange(len(moving)), np.argmax(moving)))
                heading = heading[idx]
            self.heading = np.unwrap(heading)

    def _i(self, t, y):
        return np.interp(t, self.t, y)

    def pos(self, t):
        return np.stack([self._i(t, self.p[:, k]) for k in range(self.p.shape[1])], -1)

    def vel(self, t):
        return np.stack([self._i(t, self.v[:, k]) for k in range(self.v.shape[1])], -1)


def _catmull(tk, y, t):
    m = np.gradient(y, tk) if len(tk) > 1 else np.zeros_like(y)
    i = np.clip(np.searchsorted(tk, t, "right") - 1, 0, len(tk) - 2)
    h = tk[i + 1] - tk[i]
    s = np.clip((t - tk[i]) / h, 0, 1)
    return ((2*s**3 - 3*s**2 + 1) * y[i] + (s**3 - 2*s**2 + s) * h * m[i]
            + (3*s**2 - 2*s**3) * y[i + 1] + (s**3 - s**2) * h * m[i + 1])


def link(a, b, ru, rv, up, stretch=1.08):
    """Ellipsoid spanning a->b. Returns centre, rotation (columns u,v,w), radii."""
    a, b = np.broadcast_arrays(np.asarray(a, float), np.asarray(b, float))
    w = normalize(b - a)
    u = normalize(np.cross(np.broadcast_to(up, w.shape), w))
    v = np.cross(w, u)
    half = float(np.linalg.norm(b - a, axis=-1).flat[0]) / 2 * stretch
    return (a + b) / 2, np.stack([u, v, w], -1), (ru, rv, half)


class Animal:
    """Articulated target. Subclasses return body-frame links (x forward, y left, z up)."""
    centre_height = 0.0
    radius = 1.0

    def __init__(self, name, waypoints, scale=1.0, albedo=(.24, .17, .11), warmth=0.6):
        self.name, self.path, self.scale = name, Path(waypoints), scale
        self.albedo, self.warmth = np.array(albedo), warmth
        parts = self.parts(np.zeros(1))
        self.radii = np.array([p[0][2] for p in parts]) * scale
        self.tint = np.array([p[1] for p in parts])
        self.heat = np.array([p[2] for p in parts])

    def centre(self, t):
        return self.path.pos(t) + np.array([0, 0, self.centre_height * self.scale])

    def attitude(self, t):
        h = self.path._i(t, self.path.heading)
        c, s, z, o = np.cos(h), np.sin(h), np.zeros_like(h), np.ones_like(h)
        return np.stack([np.stack([c, -s, z], -1), np.stack([s, c, z], -1), np.stack([z, z, o], -1)], -2)

    def pose(self, t):
        R, p = self.attitude(t), self.path.pos(t)
        parts = self.parts(t)
        n = len(t)
        C = np.stack([np.broadcast_to(q[0][0], (n, 3)) for q in parts]) * self.scale
        Q = np.stack([np.broadcast_to(q[0][1], (n, 3, 3)) for q in parts])
        return np.einsum("tij,ptj->pti", R, C) + p, np.einsum("tij,ptjk->ptik", R, Q)


Z, Y = np.array([0., 0, 1]), np.array([0., 1, 0])


class Quadruped(Animal):
    """Deer proportions at scale 1 (about 1.0 m at the shoulder). Gait is driven by distance walked."""
    centre_height = 0.85
    radius = 1.3
    stride = 1.5

    def parts(self, t):
        d = self.path._i(t, self.path.dist) / self.scale
        ph = 2 * np.pi * d / self.stride
        speed = np.linalg.norm(self.path.vel(t), axis=-1) / self.scale
        amp = 0.5 * np.clip(speed / 1.2, 0, 1)
        nod = 0.04 * np.sin(2 * ph) * np.clip(speed, 0, 1) + 0.03 * np.sin(1.3 * t)
        P = lambda x, y, z: np.stack(np.broadcast_arrays(x + 0 * t, y + 0 * t, z + 0 * t), -1)
        out = [
            (link(P(-.55, 0, .92), P(.5, 0, .95), .19, .23, Z), 1.0, 1.0),
            (link(P(.15, 0, .93), P(.6, 0, 1.0), .17, .22, Z), 1.05, 1.05),
            (link(P(.5, 0, 1.0), P(.82, 0, 1.38 + nod), .08, .11, Z), 1.1, 1.1),
            (link(P(.75, 0, 1.44 + nod), P(1.10, 0, 1.34 + nod), .07, .085, Z), 1.0, 1.35),
            (link(P(.76, .06, 1.5 + nod), P(.72, .17, 1.63 + nod), .03, .045, Z), 1.2, 1.2),
            (link(P(.76, -.06, 1.5 + nod), P(.72, -.17, 1.63 + nod), .03, .045, Z), 1.2, 1.2),
            (link(P(-.6, 0, 1.0), P(-.72, 0, .82), .05, .06, Z), 2.6, .8),
        ]
        for x, y, off in ((.42, .11, 0), (.42, -.11, np.pi), (-.48, .11, 1.5*np.pi), (-.48, -.11, .5*np.pi)):
            a = amp * np.sin(ph + off)
            k = a - 0.7 * amp * np.clip(np.cos(ph + off), 0, 1)
            hip = P(x, y, .82)
            knee = hip + .42 * np.stack([np.sin(a), 0 * t, -np.cos(a)], -1)
            foot = knee + .40 * np.stack([np.sin(k), 0 * t, -np.cos(k)], -1)
            out.append((link(hip, knee, .075, .06, Y), .9, .8))
            out.append((link(knee, foot, .035, .03, Y), .7, .5))
        return out


class Bird(Animal):
    """Large bird, about 1.5 m wingspan at scale 1."""
    radius = 1.0
    flap_hz = 3.2

    def attitude(self, t):
        R = super().attitude(t)
        rate = np.interp(t, self.path.t, np.gradient(self.path.heading, self.path.t))
        roll = -np.arctan(np.linalg.norm(self.path.vel(t), axis=-1) * rate / 9.81)  # coordinated turn
        c, s, z, o = np.cos(roll), np.sin(roll), 0 * t, 0 * t + 1
        X = np.stack([np.stack([o, z, z], -1), np.stack([z, c, -s], -1), np.stack([z, s, c], -1)], -2)
        return R @ X

    def parts(self, t):
        P = lambda x, y, z: np.stack(np.broadcast_arrays(x + 0 * t, y + 0 * t, z + 0 * t), -1)
        ph = 2 * np.pi * self.flap_hz * t
        a, b = .55 * np.sin(ph) + .1, .8 * np.sin(ph - .9)
        out = [(link(P(-.25, 0, 0), P(.22, 0, 0), .075, .08, Z), 1.0, 1.0),
               (link(P(.2, 0, .02), P(.36, 0, .04), .045, .045, Z), 2.4, 1.3),
               (link(P(-.22, 0, 0), P(-.45, 0, .01), .08, .015, Z), 2.2, .5)]
        for s in (1, -1):
            root = P(.05, .05 * s, .03)
            mid = root + .36 * np.stack([0 * t, s * np.cos(a), np.sin(a)], -1)
            tip = mid + .38 * np.stack([-.25 + 0 * t, s * np.cos(b), np.sin(b)], -1) / np.sqrt(1 + .25**2)
            # up hint must stay off the wing axis; body x gives chordwise v
            out.append((link(root, mid, .015, .13, np.array([1., 0, 0])), .9, .45))
            out.append((link(mid, tip, .012, .10, np.array([1., 0, 0])), .6, .35))
        return out


class World:
    def __init__(self, seed, env, animals, static, focus):
        """static: list of (centre, radii, yaw, albedo, solar_gain, leafiness); focus: ground xy of interest."""
        self.env, self.animals = env, animals
        yaw = np.array([s[2] for s in static])
        c, s, z, o = np.cos(yaw), np.sin(yaw), 0 * yaw, 0 * yaw + 1
        self.C = np.array([q[0] for q in static], float)
        self.R = np.stack([np.stack([c, -s, z], -1), np.stack([s, c, z], -1), np.stack([z, z, o], -1)], -2)
        self.n_static = len(static)
        self.radii = np.concatenate([np.array([q[1] for q in static], float)] + [a.radii for a in animals])
        self.albedo = np.concatenate([np.array([q[3] for q in static], float)]
                                     + [np.clip(a.albedo * a.tint[:, None], 0, .9) for a in animals])
        self.leaf = np.concatenate([np.array([q[5] for q in static], float)] + [np.zeros(len(a.radii)) for a in animals])
        # base temperature and how strongly the sun heats each primitive
        core = [env.air_c + a.warmth * (38 - env.air_c) * a.heat * .6 for a in animals]
        self.temp = np.concatenate([np.full(self.n_static, env.air_c)] + core)
        self.solar = np.concatenate([np.array([q[4] for q in static], float)] + [np.full(len(a.radii), .3) for a in animals])
        self.obj = np.concatenate([np.zeros(self.n_static, int)]
                                  + [np.full(len(a.radii), i + 1) for i, a in enumerate(animals)])
        self.tex_fine = Texture(rng(seed, "tex_fine"), .02, 1.2)
        self.tex_mid = Texture(rng(seed, "tex_mid"), .25, 1.8)
        self.tex_cloud = Texture(rng(seed, "tex_cloud"), .004, 3.2)
        el, az = np.radians(env.sun_el), np.radians(env.sun_az)
        self.sun = np.array([np.sin(az) * np.cos(el), np.cos(az) * np.cos(el), np.sin(el)])
        g = rng(seed, "cloud_transit")
        self._cloud = [(f, g.uniform(0, 2 * np.pi)) for f in (.11, .23, .41)]
        self.focus = np.asarray(focus, float)
        self._bake_shadows()

    def sun_level(self, t):
        """Fraction of direct sun as clouds pass, in [1 - cloud_transit, 1]."""
        s = sum(np.sin(2 * np.pi * f * t + p) for f, p in self._cloud) / 3
        return 1 - self.env.cloud_transit * (.5 + .5 * np.tanh(3 * s))

    def pose(self, t):
        n = len(t)
        parts = [a.pose(t) for a in self.animals]
        C = np.concatenate([np.broadcast_to(self.C[:, None], (self.n_static, n, 3))] + [p[0] for p in parts])
        R = np.concatenate([np.broadcast_to(self.R[:, None], (self.n_static, n, 3, 3))] + [p[1] for p in parts])
        return C, R

    def _bake_shadows(self, n=900, cell=.15):
        ax = (np.arange(n) - n / 2) * cell
        lit = np.ones((n, n), np.float32)
        slope = self.sun[:2] / self.sun[2]
        for i in range(self.n_static):
            r, c = self.radii[i], self.C[i]
            if r.max() > 25:
                continue  # distant hills
            reach = r.max() * (1 + np.linalg.norm(slope))
            at = c[:2] - slope * c[2] - self.focus
            lo = np.clip(np.floor((at - reach) / cell + n / 2).astype(int), 0, n)
            hi = np.clip(np.ceil((at + reach) / cell + n / 2).astype(int) + 1, 0, n)
            if (hi <= lo).any():
                continue
            X, Yy = np.meshgrid(ax[lo[0]:hi[0]] + self.focus[0], ax[lo[1]:hi[1]] + self.focus[1])
            P = np.stack([X, Yy, 0 * X], -1).reshape(-1, 3)
            M = self.R[i].T / r[:, None]
            hit = ray_blocked((P - c) @ M.T, np.broadcast_to(M @ self.sun, P.shape)).reshape(X.shape)
            lit[lo[1]:hi[1], lo[0]:hi[0]][hit] = 0.12 if self.leaf[i] else 0
        self.shadow, self._sh = lit, (n, cell)

    def static_light(self, P):
        """Direct-sun visibility at points, from the baked shadow map (projected along the sun)."""
        n, cell = self._sh
        xy = P[:, :2] - self.sun[:2] / self.sun[2] * P[:, 2:3] - self.focus
        ij = np.rint(xy / cell + n / 2).astype(int)
        ok = ((ij >= 0) & (ij < n)).all(1)
        out = np.ones(len(P), np.float32)
        out[ok] = self.shadow[ij[ok, 1], ij[ok, 0]]
        return out


def ray_blocked(o, d):
    a, b = (d * d).sum(-1), (o * d).sum(-1)
    p = o - (b / a)[:, None] * d
    return ((p * p).sum(-1) < 1) & (b < 0)
