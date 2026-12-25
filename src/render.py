"""Ray caster. Every image row carries its own time, so rolling shutter is geometric, not warped in."""
import numpy as np
from .util import normalize, rng
from .world import ray_blocked


class Camera:
    """Intrinsics, lens distortion and a time-varying pose.

    position: Path of world (east, north, up) metres. angles: Path of (azimuth clockwise from north, elevation above
    horizontal, roll clockwise as seen from behind) in degrees. Platform shake is added on top.
    """

    def __init__(self, width, height, fov_deg, pitch_um, fnum, k1, position, angles, shake, seed):
        self.w, self.h = width, height
        self.f = width / 2 / np.tan(np.radians(fov_deg) / 2)   # pixels
        self.cx, self.cy, self.k1 = (width - 1) / 2, (height - 1) / 2, k1
        self.pitch = pitch_um * 1e-6
        self.focal_m, self.fnum = self.f * self.pitch, fnum
        self.aperture_m = self.focal_m / fnum
        self.ifov = 1 / self.f
        self.position, self.angles = position, angles
        # Platform vibration: hand/mast sway with a falling spectrum plus discrete tones.
        g = rng(seed, "shake")
        freqs = np.geomspace(.3, 25, 24)
        amp = freqs ** -1.0
        amp *= shake["sway_mrad"] * 1e-3 / np.sqrt((amp ** 2).sum() / 2)
        tones = [(f, a) for f, a in zip(freqs, amp)] + [(f, a * 1e-3 * np.sqrt(2)) for f, a in shake["tones"]]
        self.shake = [[(f, a * s, g.uniform(0, 2*np.pi)) for f, a in tones] for s in (1, 1, .5)]
        x, y = np.meshgrid(np.arange(width), np.arange(height))
        xd, yd = (x - self.cx) / self.f, (y - self.cy) / self.f
        xu, yu = xd.copy(), yd.copy()
        for _ in range(8):
            q = 1 + k1 * (xu**2 + yu**2) / self._rn2
            xu, yu = xd / q, yd / q
        self.rays = np.stack([xu, yu, np.ones_like(xu)], -1)

    @property
    def _rn2(self):  # k1 is expressed at the image corner
        return (self.cx**2 + self.cy**2) / self.f**2

    def pose(self, t):
        """Position (T,3) and rotation (T,3,3) with columns right, down, forward."""
        t = np.atleast_1d(np.asarray(t, float))
        o = self.position.pos(t)
        az, el, roll = np.radians(self.angles.pos(t)).T
        j = [sum(a * np.sin(2*np.pi*f*t + p) for f, a, p in ax) for ax in self.shake]
        az, el, roll = az + j[0], el + j[1], roll + j[2]
        fwd = np.stack([np.sin(az)*np.cos(el), np.cos(az)*np.cos(el), np.sin(el)], -1)
        right = np.stack([np.cos(az), -np.sin(az), 0*az], -1)
        down = np.cross(fwd, right)
        c, s = np.cos(roll)[:, None], np.sin(roll)[:, None]
        return o, np.stack([c*right + s*down, c*down - s*right, fwd], -1)

    def project(self, P, t):
        """World points (T,3) at times (T,) -> distorted pixels and forward depth."""
        o, R = self.pose(t)
        q = np.einsum("tij,ti->tj", R, P - o)
        z = np.where(np.abs(q[:, 2]) < 1e-6, 1e-6, q[:, 2])
        x, y = q[:, 0] / z, q[:, 1] / z
        d = 1 + self.k1 * (x*x + y*y) / self._rn2
        return np.stack([x*d*self.f + self.cx, y*d*self.f + self.cy], -1), q[:, 2]

    def project_rolling(self, pos_fn, row_time):
        """Pixel where a moving point is actually recorded: solves row(t) == row being read at t."""
        v = np.array([self.cy])
        for _ in range(12):
            t = row_time(np.clip(v, -self.h, 2 * self.h))
            uv, z = self.project(pos_fn(t), t)
            v = uv[:, 1]
        return uv[0], float(z[0]), float(t[0])


def trace(world, cam, t_rows, jitter=(0., 0.), only=None):
    """Nearest hit per pixel. t_rows gives each row's time. `only` restricts to one object id."""
    h, w = cam.h, cam.w
    o, Rc = cam.pose(t_rows)
    rays = cam.rays + np.array([jitter[0] / cam.f, jitter[1] / cam.f, 0])
    d = rays @ np.swapaxes(Rc, 1, 2)
    X, Y = rays[..., 0], rays[..., 1]
    XX, YY, XY2 = X * X, Y * Y, 2 * X * Y
    C, R = world.pose(t_rows)
    depth = np.full((h, w), np.inf)
    prim = np.full((h, w), -1, np.int32)          # -1 sky, -2 ground
    if only is None:
        with np.errstate(divide="ignore", invalid="ignore"):
            tg = -o[:, 2][:, None] / d[..., 2]
        g = (d[..., 2] < 0) & (tg < 4000)
        depth[g], prim[g] = tg[g], -2

    # Cull in image space, per primitive and per row
    q = np.einsum("hij,phi->phj", Rc, C - o)
    z = q[..., 2]
    rmax = world.radii.max(1)[:, None]
    ok = z > rmax
    zs = np.where(ok, z, 1)
    u, v = q[..., 0] / zs * cam.f + cam.cx, q[..., 1] / zs * cam.f + cam.cy
    # padding covers lens distortion, which moves a point by |k1| of its radius
    pad = rmax / (zs - np.where(ok, rmax, 0)) * cam.f * 1.05 + 3 + abs(cam.k1) * np.hypot(cam.cx, cam.cy)
    rows = np.arange(h)
    hit = ok & (np.abs(v - rows) <= pad) & (u + pad >= 0) & (u - pad <= w - 1)
    if only is not None:
        hit &= (world.obj == only)[:, None]
    for i in np.flatnonzero(hit.any(1)):
        r = np.flatnonzero(hit[i])
        a0 = max(int((u[i, r] - pad[i, r]).min()), 0)
        a1 = min(int((u[i, r] + pad[i, r]).max()) + 2, w)
        r = slice(r[0], r[-1] + 1)
        # |M(o + z d)|^2 = 1 with d = Rc (x, y, 1), expanded so each pixel costs a few multiplies
        M = np.swapaxes(R[i, r], 1, 2) / world.radii[i][None, :, None]
        m0 = (M @ (o[r] - C[i, r])[..., None])[..., 0]
        A = M @ Rc[r]
        Q = np.swapaxes(A, 1, 2) @ A
        B = (m0[:, None] @ A)[:, 0, :, None]
        win = (r, slice(a0, a1))
        x, y = X[win], Y[win]
        qa = (Q[:, 0, 0, None] * XX[win] + Q[:, 1, 1, None] * YY[win] + Q[:, 0, 1, None] * XY2[win]
              + 2 * Q[:, 0, 2, None] * x + 2 * Q[:, 1, 2, None] * y + Q[:, 2, 2, None])
        qb = B[:, 0] * x + B[:, 1] * y + B[:, 2]
        disc = qb * qb - qa * ((m0 * m0).sum(-1) - 1)[:, None]
        ys, xs = np.nonzero(disc > 0)
        if not len(ys):
            continue
        th = (-qb[ys, xs] - np.sqrt(disc[ys, xs])) / qa[ys, xs]
        ys, xs = ys + r.start, xs + a0
        near = (th > 0) & (th < depth[ys, xs])
        depth[ys[near], xs[near]] = th[near]
        prim[ys[near], xs[near]] = i
    return dict(depth=depth, prim=prim, d=d, o=o, C=C, R=R, t=t_rows)


def object_ids(world, g):
    return np.where(g["prim"] >= 0, world.obj[np.maximum(g["prim"], 0)], 0).astype(np.uint8)


def slant_range(g):
    return g["depth"] * np.linalg.norm(g["d"], axis=-1)


def _surfaces(world, g, cam):
    h, w = g["prim"].shape
    flat, z, d = g["prim"].ravel(), g["depth"].ravel(), g["d"].reshape(-1, 3)
    row = np.repeat(np.arange(h), w)
    gi, pi = np.flatnonzero(flat == -2), np.flatnonzero(flat >= 0)
    G = g["o"][row[gi]] + z[gi, None] * d[gi]
    P = g["o"][row[pi]] + z[pi, None] * d[pi]
    k, r = flat[pi], row[pi]
    rad = world.radii[k]
    local = np.einsum("nji,nj->ni", g["R"][k, r], P - g["C"][k, r]) / rad
    N = normalize(np.einsum("nij,nj->ni", g["R"][k, r], local / rad))
    # ground footprint: geometric mean of cross-range and foreshortened down-range pixel size
    fg = z[gi] / cam.f / np.sqrt(np.maximum(-normalize(d[gi])[:, 2], 1e-3))
    return gi, G, row[gi], fg, pi, P, N, local * rad, k, z[pi] / cam.f


def shade_visible(world, g, cam):
    """Linear RGB exitance in lux-equivalent (reflectance x illuminance), before the atmosphere."""
    e, sun = world.env, world.sun
    h, w = g["prim"].shape
    out = np.zeros((h * w, 3), np.float32)
    level = world.sun_level(g["t"])
    sun_rgb, sky_rgb = e.sun_lux * np.array([1.06, 1, .88]), e.sky_lux * np.array([.86, .98, 1.22])
    gi, G, gr, fg, pi, P, N, L, k, fp = _surfaces(world, g, cam)

    fine = world.tex_fine(G[:, 0], G[:, 1], fg)
    mid = world.tex_mid(G[:, 0], G[:, 1], fg)
    big = world.tex_mid(G[:, 0] / 9 + 31, G[:, 1] / 9 + 7, fg / 9)
    dry = np.clip(.5 + .3 * mid + .25 * big, 0, 1)[:, None]
    alb = (1 - dry) * np.array([.09, .14, .05]) + dry * np.array([.24, .21, .12])
    alb = np.clip(alb * (1 + .28 * fine[:, None]), .01, .9)
    lit = world.static_light(G) * _animal_shadow(world, g, G, gr) * level[gr] * sun[2]
    out[gi] = alb * (lit[:, None] * sun_rgb + sky_rgb)

    tex = world.tex_fine(L[:, 0] + .7 * L[:, 2] + k * 1.7, L[:, 1] + .3 * L[:, 2], fp)
    clump = world.tex_mid(L[:, 0] * 1.3 + L[:, 2] + k * 3.1, L[:, 1] * 1.3 - L[:, 2], fp)
    leaf = world.leaf[k]
    mod = np.clip(1 + (.12 + .3 * leaf) * tex + .4 * leaf * clump, .12, 2.2)
    direct = np.clip(N @ sun, 0, 1) * level[pi // w]
    moving = world.obj[k] > 0
    direct[moving] *= world.static_light(P[moving])
    amb = .5 + .5 * N[:, 2]
    out[pi] = (world.albedo[k] * mod[:, None]) * (direct[:, None] * sun_rgb + (amb * .85 + .15)[:, None] * sky_rgb)

    si = np.flatnonzero(g["prim"].ravel() == -1)
    out[si] = _sky(world, normalize(g["d"].reshape(-1, 3)[si]))
    return out.reshape(h, w, 3)


def horizon_rgb(world):
    e = world.env
    return .42 * (e.sun_lux * world.sun[2] * np.array([.95, 1, 1.02]) + 1.4 * e.sky_lux * np.array([.9, 1, 1.1]))


def _sky(world, d):
    el = np.clip(d[:, 2], 0, 1)
    hz = horizon_rgb(world)
    base = hz + (hz * np.array([.35, .55, .95]) - hz) * (1 - np.exp(-5 * el))[:, None]
    c = world.tex_cloud(np.arctan2(d[:, 0], d[:, 1]), 2.2 * el, .001)
    cover = np.clip(c * .6 + world.env.cloudiness - .5, 0, 1)[:, None]
    return base * (1 - cover) + cover * hz * 1.25


def _animal_shadow(world, g, G, gr):
    lit = np.ones(len(G), np.float32)
    slope = world.sun[:2] / world.sun[2]
    for n, a in enumerate(world.animals):
        c = a.centre(g["t"])
        s = (c[:, :2] - slope * c[:, 2:3])[gr]
        q = np.flatnonzero(((G[:, :2] - s) ** 2).sum(1) < (a.radius * a.scale * (1 + np.linalg.norm(slope))) ** 2)
        if not len(q):
            continue
        r = gr[q]
        for i in np.flatnonzero(world.obj == n + 1):
            M = np.swapaxes(g["R"][i], 1, 2) / world.radii[i][None, :, None]
            oo = np.einsum("nij,nj->ni", M[r], G[q] - g["C"][i, r])
            lit[q[ray_blocked(oo, (M @ world.sun)[r])]] = 0
    return lit


def shade_thermal(world, g, cam):
    """Surface temperature in deg C as seen in the 8-14 um band, before the atmosphere."""
    e = world.env
    h, w = g["prim"].shape
    out = np.empty(h * w, np.float32)
    gi, G, gr, fg, pi, P, N, L, k, fp = _surfaces(world, g, cam)
    # Ground keeps the static shadow pattern; moving shadows are too brief to cool it.
    mid = world.tex_mid(G[:, 0], G[:, 1], fg)
    fine = world.tex_fine(G[:, 0], G[:, 1], fg)
    out[gi] = e.air_c + e.ground_dt + e.solar_dt * (world.static_light(G) - .5) + e.ground_sd * (mid + .35 * fine)
    tex = world.tex_fine(L[:, 0] + k * 1.7, L[:, 1] + L[:, 2], fp)
    out[pi] = (world.temp[k] + world.solar[k] * e.solar_dt * np.clip(N @ world.sun, 0, 1)
               + (.35 + .5 * world.leaf[k]) * tex)
    si = np.flatnonzero(g["prim"].ravel() == -1)
    el = np.clip(normalize(g["d"].reshape(-1, 3)[si])[:, 2], 0, 1)
    out[si] = e.sky_c + (e.air_c - 1 - e.sky_c) * np.exp(-6 * el)
    return out.reshape(h, w)
