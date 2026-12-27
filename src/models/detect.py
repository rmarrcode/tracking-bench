"""Finds the bird by itself in every image and tracks it in 3D. Uses no truth outside fit()."""
import cv2
import numpy as np
from .base import Prediction, PredictionModel

SETTINGS = dict(  # window: background median, px; level: least contrast, grey levels, or `sigmas` x the noise if
    # higher; close: gap bridged, px
    visible=dict(window=61, level=9, sigmas=5, close=3),
    thermal=dict(window=23, level=9, sigmas=5, close=5))


def find_blobs(frame):
    """Patches that differ from their surroundings: pixel centres (N,2), angular size (N,), features (N,F), labels."""
    s, ifov = SETTINGS[frame.kind], 1 / frame.calibration["fx"]
    img = frame.image if frame.image.ndim == 3 else cv2.medianBlur(frame.image, 3)[..., None]
    k = s["window"]
    back = cv2.medianBlur(img, k).reshape(img.shape)
    diff = img.astype(np.float32) - back
    # a narrow view spans few degrees, so the thermal AGC stretches noise past any fixed level: scale with it
    level = max(s["level"], s["sigmas"] * 1.48 * np.median(np.abs(diff)))
    strong = (np.abs(diff).max(2) > level).astype(np.uint8)
    strong = cv2.morphologyEx(strong, cv2.MORPH_CLOSE, np.ones((s["close"],) * 2, np.uint8))
    n, labels, stats, centres = cv2.connectedComponentsWithStats(strong, connectivity=8)
    x, y, w, h, area = stats[1:].T.astype(float)
    if n == 1:
        return np.empty((0, 2)), np.empty(0), np.empty((0, 0)), labels
    flat = labels.ravel()
    mean = lambda q: np.bincount(flat, q.ravel(), n)[1:] / area
    grey = back.astype(np.float32).mean(2)
    # how busy the background is next to the blob: birds in the sky sit on nothing
    ring = cv2.blur(strong.astype(np.float32), (k, k)) * k * k
    size = np.hypot(w, h) * ifov
    feats = [np.log(area * ifov ** 2), np.log(size), np.log(w / h), area / (w * h), mean(ring) * ifov ** 2 * 1e3]
    feats += [mean(diff[..., c]) / 30 for c in range(img.shape[2])] + [mean(np.abs(diff).max(2)) / 30, mean(grey) / 100]
    if img.shape[2] == 3:
        feats += [mean(back[..., 1].astype(np.float32) - back[..., 0]) / 30]  # green or blue-grey behind it
    return centres[1:], size, np.stack(feats, 1), labels


class Logistic:
    """Class-balanced logistic regression on standardised features and their squares."""

    def fit(self, X, y, ridge=1.0):
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-6
        A, w = self._expand(X), np.where(y, .5 / y.sum(), .5 / (~y).sum()) * len(y)
        self.b = np.zeros(A.shape[1])
        for _ in range(30):
            p = 1 / (1 + np.exp(-A @ self.b))
            H = (A * (w * p * (1 - p))[:, None]).T @ A + ridge * np.eye(A.shape[1])
            self.b += np.linalg.solve(H, A.T @ (w * (y - p)) - ridge * self.b)
        return self

    def _expand(self, X):
        Z = np.clip((X - self.mu) / self.sd, -4, 4)
        return np.hstack([np.ones((len(Z), 1)), Z, Z ** 2])

    def __call__(self, X):
        return np.clip(self._expand(X) @ self.b, -12, 12)


class Smooth:
    """Kalman filter for a slowly varying value and its rate. Vector values share one covariance."""

    def __init__(self, value, sd, rate_sd, jerkiness):
        self.x, self.v, self.q = value, value * 0.0, jerkiness ** 2
        self.P = np.diag([sd ** 2, rate_sd ** 2])

    def advance(self, dt):
        F = np.array([[1, dt], [0, 1]])
        self.x = self.x + self.v * dt
        self.P = F @ self.P @ F.T + self.q * np.array([[dt ** 3 / 3, dt ** 2 / 2], [dt ** 2 / 2, dt]])

    def update(self, value, sd):
        gain = self.P[:, 0] / (self.P[0, 0] + sd ** 2)
        miss = value - self.x
        self.x, self.v = self.x + gain[0] * miss, self.v + gain[1] * miss
        self.P = self.P - np.outer(gain, self.P[0])


class Detect(PredictionModel):
    """Bearing and log-range are filtered separately: in one 3D filter, sharp bearings make the range overconfident."""
    accept = 3.0            # log-odds a blob needs, after the penalty for being far from the predicted place
    start = 5.0             # stricter when there is no track yet
    patience = 1.5          # seconds without a detection before starting again
    bearing_sd = .0015      # rad: centroid wander as the wings beat
    flap_corr = 3.0         # size errors repeat through a wing beat (about 10 frames), so trust each one less

    def fit(self, observations):
        X, y, size, rng_m = {}, {}, {}, {}
        for o in observations:
            for t in o.times():
                truth = o.truth(t)
                for name, f in o.obs(t).items():
                    if f is None:
                        continue
                    _, s, feats, labels = find_blobs(f)
                    if not len(s):
                        continue
                    n = len(s) + 1
                    on = np.bincount(labels[truth.masks[name]], minlength=n)[1:]
                    area = np.bincount(labels.ravel(), minlength=n)[1:]
                    bird = on > .35 * area
                    clear = truth.targets[name]["visibility"] > .9 and not truth.targets[name]["truncated"]
                    keep = bird | (on == 0)
                    X.setdefault(f.kind, []).append(feats[keep])
                    y.setdefault(f.kind, []).append(bird[keep])
                    if clear and bird.any():
                        i = np.argmax(np.where(bird, on, 0))
                        size.setdefault(f.kind, []).append(s[i])
                        rng_m.setdefault(f.kind, []).append(truth.targets[name]["range_m"])
        self.classify, self.span = {}, {}
        far = np.log([o.truth(t).targets[n]["range_m"] for o in observations for t in o.times() for n in o.cameras])
        self.far = far.mean(), max(far.std(), .3)  # range assumed before any size has been measured
        for k in size:
            self.classify[k] = Logistic().fit(np.vstack(X[k]), np.concatenate(y[k]))
            metres = np.log(np.array(size[k]) * rng_m[k])  # apparent wing-tip-to-tail size of this kind of bird
            mid = np.median(metres)  # robust: a blob is sometimes only a fragment of the bird
            self.span[k] = mid, max(1.48 * np.median(np.abs(metres - mid)), .05)
        if not self.span:
            raise ValueError("the bird was never detected in the training scenarios")

    def reset(self):
        self.bearing = self.log_range = None

    def predict(self, obs):
        frames = [f for f in obs.values() if f is not None and f.kind in self.span]
        if frames:
            now = min(f.timestamp for f in frames)
            self.eye = np.mean([f.position for f in frames], axis=0)
            found = [(f, *self._blobs(f)) for f in frames]
            if self.bearing is not None:
                self.bearing.advance(now - self.t)
                self.log_range.advance(now - self.t)
                if now - self.seen > self.patience:
                    self.reset()
            self.t = now
            if self.bearing is None:
                self._begin(found)
            if self.bearing is not None:
                self._update(found)
        if self.bearing is None:
            return None
        return self._locate()

    def _locate(self):
        """Both filters combined, to first order: a long thin ellipsoid, unsure along the line of sight."""
        R, length = np.exp(self.log_range.x), np.linalg.norm(self.bearing.x)
        u = self.bearing.x / length
        along = np.outer(u, u)
        across = (np.eye(3) - along) / length ** 2
        return Prediction(self.eye + R * u, R ** 2 * (self.log_range.P[0, 0] * along + self.bearing.P[0, 0] * across))

    def _blobs(self, f):
        """Per blob: world direction, log range implied by its size, log-odds of being the bird."""
        c, size, feats, _ = find_blobs(f)
        if not len(c):
            return np.empty((0, 3)), np.empty(0), np.empty(0)
        return np.array([f.ray(*q) for q in c]), self.span[f.kind][0] - np.log(size), self.classify[f.kind](feats)

    def _begin(self, found):
        best = max(((o.max(), rays[o.argmax()]) for _, rays, _, o in found if len(o)),
                   key=lambda q: q[0], default=None)
        if best and best[0] >= self.start:
            self.bearing = Smooth(best[1], .003, .3, .3)
            self.log_range = Smooth(*self.far, .2, .1)
            self.seen = self.t

    def _update(self, found):
        where = self._locate().position
        hits = []
        for f, rays, log_r, odds in found:
            if not len(rays):
                continue
            to = where - f.position
            R = np.linalg.norm(to)
            # cameras apart from the eye point see the bird shifted by an amount that depends on the unsure range
            shift = np.linalg.norm(np.cross(f.position - self.eye, to / R)) / R * np.sqrt(self.log_range.P[0, 0])
            miss = ((rays - to / R) ** 2).sum(1) / (self.bearing.P[0, 0] + self.bearing_sd ** 2 + shift ** 2)
            wrong = (log_r - np.log(R)) ** 2 / (self.log_range.P[0, 0] + .3 ** 2)
            score = odds - .5 * miss - .5 * wrong
            i = int(score.argmax())
            if score[i] >= self.accept and miss[i] <= 25:
                hits.append((f, rays[i], log_r[i], R))
        for f, d, log_r, _ in hits:
            self.log_range.update(log_r, self.span[f.kind][1] * self.flap_corr)
        for a in range(len(hits)):
            for b in range(a):
                self._triangulate(hits[a], hits[b])
        mid, sd = self.far   # stop the range running away when only noise is being detected
        self.log_range.x = float(np.clip(self.log_range.x, mid - 3 * sd, mid + 3 * sd))
        for f, d, _, R in hits:
            p = f.position + R * d - self.eye
            self.bearing.update(p / np.linalg.norm(p), self.bearing_sd)
            self.seen = self.t

    def _triangulate(self, a, b):
        """Cameras far enough apart measure range directly, with no assumption about the bird's size."""
        (f, d, _, R), (g, e, _, _) = a, b
        base = g.position - f.position
        width = np.linalg.norm(np.cross(base, d))
        sd = R * self.bearing_sd * np.sqrt(2) / max(width, 1e-9)
        if sd > .5:
            return
        k = d @ e
        s = (base @ d - (base @ e) * k) / (1 - k * k)   # distance along d to where the two rays pass closest
        if s > 0:
            self.log_range.update(np.log(np.linalg.norm(f.position + s * d - self.eye)), max(sd, .01))

