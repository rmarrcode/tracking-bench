# Bird tracking bench

A small 3D simulator for passive cameras watching a bird, with exact ground truth, a visual-tracking benchmark, and a
way to train and test models that predict the bird's 3D position. It runs headless on NumPy and OpenCV; no GPU or game
engine.

```
3D world -> ray caster -> atmosphere -> optics -> detector -> readout / ISP -> tracker or model -> score against truth
```

## Use

```sh
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m src run bird_flyby               # simulate, score, write runs/bird_flyby/viewer.html
.venv/bin/python -m src predict --test bird_flyby    # train on the other flights, predict 3D position on this one
.venv/bin/python -m src bench                        # every scenario, clean and degraded
.venv/bin/python -m src ablate bird_flyby            # remove one artifact at a time
.venv/bin/python -m src eval runs/bird_flyby --tracker mymodule:MyTracker
.venv/bin/python -m pytest -q
```

Useful options: `--physics dusk`, `--sensors src/configs/sensors/stereo.json`, `--seed 3`, `--frames 60`,
`--set env.cn2=2e-12`, `--set thermal.netd_k=0.1`; for `run`, also `--artifacts none`, `--artifacts=-haze,-turbulence`
and `--raw` (16-bit counts).

| Flight (`src/configs/waypoints/`) | What it stresses |
|---|---|
| `bird_flyby` | fast pan, vibration, moving platform, passing behind a tree |
| `bird_climb` | take-off in front of trees, then open sky, receding |
| `bird_approach` | 80 m to 31 m head-on, so apparent size changes a lot |

| Physics (`src/configs/physics/`) | |
|---|---|
| `day` | mild and overcast |
| `dusk` | 3 lux, photon-starved visible image |
| `heat` | shimmer, haze, little thermal contrast |

## Python interface

```python
from src.interface import Observation, ScenarioConfig, SensorConfig, train_and_evaluate

scenario = ScenarioConfig("my_waypoints.json", "my_physics.json")      # or ScenarioConfig.named("bird_flyby", "dusk")
sensors = SensorConfig({"left": {"type": "visible", "offset": [-1.5, 0, 0]},   # metres east, north, up
                        "right": {"type": "visible", "offset": [1.5, 0, 0]},
                        "ir": {"type": "thermal", "fov": 30}})
o = Observation(scenario, sensors)
o.obs(1.5)              # {"left": Frame, "right": Frame, "ir": Frame}; None for a dropped frame
o.save("runs/mine")     # then o.write_viewer("runs/mine"), o.export_images("runs/mine")

flight = ScenarioConfig.named
train_and_evaluate(["mean", "detect"], [flight("bird_climb"), flight("bird_approach")], [flight("bird_flyby")], sensors)
```

A `Frame` has the image, timestamp, lens calibration and the exact camera pose, and nothing about the bird.
`o.truth(t)` is for `fit` and scoring only.

Models live in `src/models/` and inherit `PredictionModel`: `fit(observations)`, `reset()` before each flight, and
`predict(obs)`, which returns `[x, y, z]` in world metres or `None`.

- `mean`: the average training position. The floor to beat.
- `detect`: finds the bird unaided with a trained blob classifier, then tracks bearing and range. Range comes from
  apparent size, or from triangulation when cameras are far enough apart.

Every sensor default is in `src/scenarios.py`.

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
  `python -m src images runs/<name>`.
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

- `detect` with one viewpoint infers range from apparent size, so it is typically 6 to 11 m off at 30 to 80 m; the
  `stereo.json` sensors bring that under 1 m. Trained on `day` only, it fails at `dusk` and barely helps in `heat`.
- Shapes are ellipsoids on flat ground, so appearance is simplified. Good for geometry and sensor
  effects; not evidence of how a learned detector performs on real footage.
- Sensor values are typical of their class, not calibrated to a particular camera.
- Turbulence uses standard strength formulas, but the spatial correlation of the shimmer is a tuning choice.
- No rain, fog banks, lens flare or sound.
