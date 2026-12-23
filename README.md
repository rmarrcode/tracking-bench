# p1sim

A small 3D simulator for passive cameras, with exact ground truth and a visual-tracking benchmark. Scenes are wildlife
observation. It runs headless on NumPy and OpenCV; no GPU or game engine.

```
3D world -> ray caster -> atmosphere -> optics -> detector -> readout / ISP -> tracker -> score against truth
```

## Use

```sh
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m p1sim run dusk_foxes             # simulate, score, write runs/dusk_foxes/viewer.html
.venv/bin/python -m p1sim bench                      # every scenario, clean and degraded
.venv/bin/python -m p1sim ablate bird_flyby          # remove one artifact at a time
.venv/bin/python -m p1sim eval runs/dusk_foxes --tracker mymodule:MyTracker
.venv/bin/python -m pytest -q
```

Useful options for `run`: `--seed 3`, `--frames 60`, `--artifacts none`, `--artifacts=-haze,-turbulence`, `--raw` (16-bit
counts), `--set env.cn2=2e-12`, `--set thermal.netd_k=0.1`. Every sensor and environment setting is in
`p1sim/scenarios.py`.

| Scenario | What it stresses |
|---|---|
| `meadow_deer` | trunk and bush occlusion, passing clouds, auto-exposure |
| `heat_haze` | 400 m telephoto, shimmer, low contrast; the deer is colder than the ground |
| `dusk_foxes` | 3 lux, photon-starved visible image, two similar targets crossing |
| `bird_flyby` | fast pan, vibration, moving platform, rolling shutter |

## Sensors

Both are passive: they emit nothing and measure no range. Depth exists only in the truth.

**Visible (480x360 CMOS).** Rolling shutter, motion blur, Airy and defocus blur, vignetting, veiling glare, lateral
chromatic aberration, dust, photon shot noise, read and row noise, PRNU/DSNU, hot and blinking pixels, full-well clipping,
12-bit ADC, Bayer mosaic, lagging auto-exposure, sharpening, JPEG.

**Thermal (160x120 uncooled LWIR).** 8-14 um blackbody radiance, bolometer time lag, NETD noise, column stripes, fixed
pattern that drifts until the next shutter calibration (which freezes the image), narcissus, dead pixels, automatic
gain that pumps.

**Shared.** Haze, optical turbulence set by Cn2 (shimmer and blur grow with range), clock jitter, dropped frames.

Artifact names for `--artifacts`: `rolling_shutter motion_blur haze turbulence optics noise fixed_pattern defects
auto_exposure isp thermal_lag nuc drops`. Each has its own random stream, so removing one does not reshuffle the others.

## Output

- `sensor/`: images, timestamps, exposure metadata and lens calibration. This is all a tracker receives.
- `images/`: annotated side-by-side frames and `overview.png` (green = truth, orange = tracker). For existing runs:
  `python -m p1sim images runs/<name>`.
- `truth/`: camera pose; target position, velocity, range, bearing; visible and full (amodal) boxes; visible
  fraction; masks (pixel value = target id); depth (16-bit PNG, centimetres, 0 = sky, saturates at 655 m).

Truth accounts for rolling shutter: each target is solved at the instant its own row was exposed. Boxes and masks are
geometric, so they do not include turbulent shimmer; `shimmer_px` gives the apparent offset at the target.

## Trackers

```python
class MyTracker:
    def init(self, image, box): ...            # [x0, y0, x1, y1] on the first clear frame
    def update(self, image, dt): ...           # -> (box or None, score); None = not visible
```

Each tracker is initialised once from truth and never re-seeded. IoU is measured against the full box. When less than
15% of a target is visible, reporting a box counts as a false report instead.

## Limits

- Shapes are ellipsoids on flat ground, so appearance is simplified. Good for geometry and sensor
  effects; not evidence of how a learned detector performs on real footage.
- Sensor values are typical of their class, not calibrated to a particular camera.
- Turbulence uses standard strength formulas, but the spatial correlation of the shimmer is a tuning choice.
- No rain, fog banks, lens flare or sound.
