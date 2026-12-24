import numpy as np
import pytest
from src import render
from src.atmosphere import tilt_sigma
from src.sensors import SENSORS, demosaic, radiance_to_temp, temp_to_radiance
from util import build


def make(name, sensor, arts, **over):
    w, cams, _ = build(name, **over)
    return SENSORS[sensor](w, *cams[sensor], frozenset(arts), 0, 30.)


def test_shot_noise_follows_photon_transfer_curve():
    s = make("bird_climb", "visible", ["noise"], **{"visible.samples": 1})
    a, b = (s.capture(i, 1.0)["raw"].astype(float) for i in (1, 2))   # same instant, new noise
    mean, half = (a + b) / 2 - s.cfg["black_dn"], (a - b) ** 2 / 2
    dn_per_e = (4095 - s.cfg["black_dn"]) / s.cfg["full_well_e"]
    ok = (mean > 200) & (mean < 3000)
    var = half[ok].mean() - (np.hypot(2.5, 5) ** 2 + .8 ** 2) * dn_per_e ** 2 - 1 / 12
    assert var / mean[ok].mean() == pytest.approx(dn_per_e, rel=.04)


def test_thermal_temporal_noise_matches_netd():
    s = make("bird_climb", "thermal", ["noise"])
    a, b = (s.capture(i, 1.0)["raw"].astype(float) for i in (1, 2))
    want = s.cfg["netd_k"] * np.sqrt(1 + .35 ** 2 + .25 ** 2) / s.cfg["k_per_count"]
    assert (a - b).std() / np.sqrt(2) == pytest.approx(want, rel=.1)


def test_shimmer_rms_matches_turbulence_theory():
    s = make("bird_flyby/heat", "visible", ["turbulence"], **{"visible.fov": 2.5})
    L = np.full(s.shape, 400.)
    rms = np.sqrt(np.mean([(s.turb.field(t, L) ** 2).mean() for t in np.arange(0, 40, 1.7)]))
    want = tilt_sigma(s.world.env.cn2, 400, s.cam.aperture_m) / s.cam.ifov
    assert rms == pytest.approx(want, rel=.2)


def test_blackbody_lookup_round_trip():
    t = np.array([-40., 0, 30, 60])
    assert np.allclose(radiance_to_temp(temp_to_radiance(t)), t, atol=.01)


def test_demosaic_keeps_channel_order():
    raw = np.zeros((16, 16), np.float32)
    raw[::2, ::2] = 1  # red sites
    assert np.allclose(demosaic(raw)[4:-4, 4:-4].mean((0, 1)), (0, 0, 1))  # BGR


def test_nuc_freezes_then_recovers():
    s = make("bird_flyby/dusk", "thermal", ["nuc", "noise"], **{"thermal.age_since_nuc_s": 59.95, "thermal.nuc_freeze_s": .1})
    f = [s.capture(i, i / 30) for i in range(8)]
    flags = [x["meta"]["nuc"] for x in f]
    k = flags.index(True)
    assert sum(flags) == 3 and k > 0
    assert all((f[j]["raw"] == f[k - 1]["raw"]).all() for j in range(k, k + 3))
    assert (f[k + 3]["raw"] != f[k + 2]["raw"]).any()


def test_fixed_pattern_drift_resets_at_nuc():
    s = make("bird_flyby/dusk", "thermal", ["fixed_pattern"], **{"thermal.fpn_drift_k_per_s": .05})
    clean = make("bird_flyby/dusk", "thermal", [])
    ref = clean.capture(0, 0.)["raw"].astype(float)
    aged = (s.capture(0, 0.)["raw"] - ref).std()
    s.last_nuc = 0.
    assert (s.capture(0, 0.)["raw"] - ref).std() < aged / 5


def test_auto_exposure_lags_a_lighting_step():
    s = make("bird_climb", "visible", ["auto_exposure"], **{"visible.samples": 1, "env.cloud_transit": 0.})
    te = s.te
    s.world.env.sun_lux /= 4
    s.world.env.sky_lux /= 4
    got = []
    for i in range(12):
        s.capture(i, 0.)
        got.append(s.te / te)
    assert 1.05 < got[0] < 1.6 and got[-1] > 2.8 and np.all(np.diff(got) > 0)


def test_dusk_uses_long_exposure_and_gain():
    s = make("bird_flyby/dusk", "visible", [])
    assert s.te == pytest.approx(.016) and s.gain > 4


def test_toggling_one_artifact_leaves_other_noise_unchanged():
    a = make("bird_flyby/dusk", "thermal", ["noise"]).gen("noise", 3).standard_normal(4)
    b = make("bird_flyby/dusk", "thermal", ["noise", "defects", "nuc"]).gen("noise", 3).standard_normal(4)
    assert (a == b).all()
