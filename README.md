# Bird tracking bench

A small 3D simulator for passive cameras watching a bird, with exact ground truth, a visual-tracking benchmark

## Interface

Observation(
    ScenarioConfig(
        waypoints_path,
        physical_constants_path
    ),
    SensorConfig(
        sensors
    ),
    ARTIFACTS = ("rolling_shutter", "motion_blur", "haze", "turbulence", "optics", "noise", "fixed_pattern",
             "defects", "auto_exposure", "isp", "thermal_lag", "nuc", "drops"),
    fps=30.0,
    frames=100,
    conditions=("partial_occlusion", "full_occlusion", "motion_blur", "low_resolution", "noise", "illumination",
                "missing")    # any of these; none by default
)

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
.venv/bin/python -m src run bird_flyby --conditions full_occlusion,noise   # harder viewing; or --conditions all
.venv/bin/python -m src stress bird_flyby            # each condition on its own, then all at once
.venv/bin/python -m src eval runs/bird_flyby --tracker mymodule:MyTracker
.venv/bin/python -m pytest -q
```

To see what a trained model detects, add its boxes to runs you already have, then open their `viewer.html`:

```sh
.venv/bin/python -m src detections runs/bird_flyby     # newest checkpoint in occlusion_exp/model_artifacts/model0/
.venv/bin/python -m src detections occlusion_exp/train/*/bird_dive --checkpoint path/to/checkpoint.pt
```

Orange is the model, green the truth; pick `model0_0` in the list if the run also has tracker results. No box is drawn
below 50% confidence. `model0` was trained on the visible camera with its 1.7° lens, so older, wider runs do not suit it.

Useful options: `--physics dusk`, `--sensors stereo`, `--seed 3`, `--frames 60`,
`--set env.cn2=2e-12`, `--set thermal.netd_k=0.1`; for `run`, also `--artifacts none`, `--artifacts=-haze,-turbulence`
and `--raw` (16-bit counts). `thermal.*` settings and the thermal artifacts need a setup with a thermal camera, such as
`--sensors dual`.

| Flight (`src/configs/waypoints/`) | What it stresses |
|---|---|
| `bird_flyby` | crossing below the tree tops, passing behind a tree (6 s) |
| `bird_climb` | take-off, climbing to 6 m between trees while receding by 60 m (10 s) |
| `bird_approach` | 1 km to 500 m head-on between trees, so apparent size doubles (20 s) |
| `bird_circle` | banked circles between trees, rising from 3 m to 6 m: seen from every side (12 s) |
| `bird_dive` | drop from tree-top height (8 m) to 2.5 m, then levels out between trees (8 s) |
| `bird_landing` | glides down between trees and settles on the ground: no motion to go by at the end (10 s) |
| `bird_recede` | straight away from the camera between trees, tail-on (8 s) |
| `bird_treeline` | low, slow crossing behind three trees: repeated loss (8 s) |
| `bird_uturn` | crosses between trees, turns and crosses back: its motion across the image reverses (10 s) |
| `bird_zigzag` | weaves between trees every 3 s: direction and bank keep reversing (12 s) |

Every flight stays among the trees, 1 m to 8.5 m above the ground, and inside the view of cameras that neither move
nor turn. That view is only 22 m wide at 740 m, so birds that cross it fly slowly, at about 2 to 8 m/s. After changing a
flight, run `python tools/aim.py` to point the cameras at the middle of it; a route that does not fit is refused.

| Sensors (`--sensors`) | |
|---|---|
| `default` | one visible camera about 1 km from the bird, which covers about 10 to 50 pixels (`bird_approach` starts at 1 km and closes to 500 m) |
| `dual` | a visible and a thermal camera on one platform, 500 m to 1 km away |
| `stereo` | two visible cameras 40 m apart (20 m for `bird_approach`), 500 m to 1 km away |

The lenses are telephoto (both 1.7° across), so at 740 m the 1.5 m
bird typically covers about 20 pixels in the thermal image and about 65 in the visible one (area of its mask, which
swings about 2x through a wing beat). The mount is fixed and only vibrates
a little.

| Physics (`src/configs/physics/`) | |
|---|---|
| `day` | mild and overcast |
| `dusk` | 3 lux, photon-starved visible image |
| `heat` | shimmer, haze, little thermal contrast |

## Python interface

```python
from src.interface import Observation, ScenarioConfig, SensorConfig, train_and_evaluate

scenario = ScenarioConfig("my_waypoints.json", "my_physics.json")      # or ScenarioConfig.named("bird_flyby", "dusk")
sensors = SensorConfig({"left": {"type": "visible", "position": [-20, 0, 2.5], "angles": [1.5, .3, 0]},
                        "right": {"type": "visible", "position": [20, 0, 2.5], "angles": [-1.5, .3, 0]},
                        "ir": {"type": "thermal", "fov": 8, "position": [[0, 0, 0, 2.5], [6, 6, 0, 2.5]],
                               "angles": [[0, -3, .3, 0], [6, 3, .3, 0]]}})   # or SensorConfig.named("stereo", "bird_flyby")
o = Observation(scenario, sensors)
o.obs(1.5)              # {"left": Frame, "right": Frame, "ir": Frame}; None for a dropped frame
o.save("runs/mine")     # then o.write_viewer("runs/mine"), o.export_images("runs/mine")

flight = ScenarioConfig.named
train_and_evaluate(["mean", "detect"], [flight("bird_climb"), flight("bird_approach")], [flight("bird_flyby")], sensors)
```

Each sensor has an absolute `position` (metres east, north, up) and `angles` (degrees: azimuth clockwise from north,
elevation above the horizontal, roll clockwise as seen from behind). Each is either three fixed numbers or keyframes
`[[t, a, b, c], ...]`, joined smoothly and held before the first and after the last. Platform vibration is added on top.
Because positions are absolute, a sensor setup has one file per flight: `src/configs/sensors/<setup>/<flight>.json`,
for the setups listed above (`stereo` is 40 m wide because a narrow base measures nothing at these ranges).
`--sensors` takes a setup name, your own folder of `<flight>.json` files, or a single JSON file. In these files every camera is fixed, and
its direction is solved from the flight path: after changing a flight, run `python tools/aim.py <flight>` to rewrite its sensor files.

A `Frame` has the image, timestamp, lens calibration and the exact camera pose, and nothing about the bird.
`o.truth(t)` is for `fit` and scoring only.

Models live in `src/models/` and inherit `PredictionModel`: `fit(observations)`, `reset()` before each flight, and
`predict(obs)`, which returns `Prediction(position, covariance)` or `None`. `position` is `[x, y, z]` in world metres;
`covariance` is the 3x3 matrix of its expected error in the same axes, in square metres (large = unsure). Scoring uses
only the position so far.

- `mean`: the average training position, with the spread of those positions as covariance. The floor to beat.
- `detect`: finds the bird unaided with a trained blob classifier, then tracks bearing and range. Range comes from
  apparent size, or from triangulation when cameras are far enough apart. Its covariance comes from the two filters and is
  usually much longer along the line of sight than across it.

Every sensor default is in `src/scenarios.py`.

## Sensors

Both are passive: they emit nothing and measure no range. Depth exists only in the truth.

**Visible (480x360 CMOS).** Rolling shutter, motion blur, Airy and defocus blur, vignetting, veiling glare, lateral
chromatic aberration, dust, photon shot noise, read and row noise, PRNU/DSNU, hot and blinking pixels, full-well clipping,
12-bit ADC, Bayer mosaic, lagging auto-exposure, sharpening, JPEG.

**Thermal (272x204 uncooled LWIR).** 8-14 um blackbody radiance, bolometer time lag, NETD noise, column stripes, fixed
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
  fraction; masks (pixel value = target id); depth (16-bit PNG, decimetres, 0 = sky, saturates at 6.5 km).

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

- `detect` with one viewpoint infers range from apparent size, so it is typically 30% off (about 180 m at 600 m);
  the `stereo` sensors bring that to about 25 m. Trained on `day` only, it fails at `dusk` and barely helps in `heat`.
- Shapes are ellipsoids on flat ground, so appearance is simplified. Good for geometry and sensor
  effects; not evidence of how a learned detector performs on real footage.
- Sensor values are typical of their class, not calibrated to a particular camera.
- Turbulence uses standard strength formulas, but the spatial correlation of the shimmer is a tuning choice.
- No rain, fog banks, lens flare or sound.

## Experiments

### Occlusion and degraded observations

Conditions make an observation harder. They are off by default and combine freely:

| Condition | What happens | Settings (defaults) |
|---|---|---|
| `partial_occlusion` | the bird passes behind a row of stems that hides about half of it | `at=.35 seconds=1.5 coverage=.5` |
| `full_occlusion` | a bush hides the bird completely, then it reappears | `at=.8 seconds=1.0` |
| `motion_blur` | 25 ms shutter and a mount that vibrates 3x as much | `shutter_ms=25 vibration=3` |
| `low_resolution` | same view, half as many pixels across | `factor=2` |
| `noise` | visible: gain held at 24x, so fewer photons; thermal: 0.2 K noise | `gain=24 netd_k=.2` |
| `illumination` | clouds take up to 85% of the direct sun; exposure lags behind (visible only) | `depth=.85` |
| `missing` | 10% single lost frames, plus gaps of about 0.3 s | `drop_prob=.1 outages_per_s=.8 outage_s=.3` |

```sh
python -m src run bird_flyby --conditions full_occlusion --set full_occlusion.seconds=2 --set 'full_occlusion.at=[.3,.8]'
```
```python
o = Observation(scenario, sensors, conditions={"full_occlusion": {"seconds": 2}, "noise": {}})
```

- `at` is the middle of the event as a fraction of the observed time. Events are shortened to at most 30% (partial) or
  20% (full) of that time. Observe at least 2 s (60 frames), or the tracker gets no clear view to start from.
- The occluders are objects in the 3D world, 6 m in front of the bird, so masks, visible fraction and depth account
  for them. They slide across the line of sight and may hang in mid-air: they are stand-ins, not scenery.
- A missing frame is `None` from `obs(t)` and a gap in `sensor/`; the truth is still there.
- A condition switches on the artifacts it works through, so `--artifacts none --conditions noise` isolates one.
- `predict --conditions ...` applies them to both the training and the test flights.
- Runs are saved as `runs/<flight>_<condition>`, or `runs/<flight>_combined` for several.

### Training under occlusion

```sh
python src/experiment.py --model model0          # WANDB_MODE=offline to log locally only
python src/experiment.py --model model0 detector_baseline   # train both and compare them after every epoch
python src/experiment.py --sets 2 --frames 60 --epochs 3     # a quick try, in an empty occlusion_exp/
```

Renders `--sets` random sets (each condition and artifact on with a 25% chance) into `occlusion_exp/train/` and, for the
held-out `bird_flyby`, `occlusion_exp/test/`, then trains on them. Each epoch is logged to wandb and saved in
`occlusion_exp/model_artifacts/<model>/checkpoint.pt`; running again continues from there. 100 sets of whole flights
need about 40 GB.

Training runs on an NVIDIA or Apple GPU if there is one, else on the CPU; `--device cpu` (or `cuda:1`, `mps`) overrides
that. Rendering, and the Kalman filter of `model0`, always run on the CPU.

`model0` detects and tracks, trained together. A small CNN gives, per frame, where the bird is, its box, how far it is
and how sure it is; a Kalman filter in world coordinates turns that into a track and coasts through hidden and lost
frames. The loss is the criterion on the filtered track, which also reaches the CNN through the filter, plus
`detection_loss` (where the bird is, or that it cannot be seen), `box_loss` (its size) and `distance_loss` (how far it
is, judged from one frame). Each is logged separately.

`detector_baseline` is the detection phase of `model0` alone: the same CNN without the filter. Its position is that of the
detection in each single frame, so it means nothing where the bird is hidden.

With several models, each epoch trains and tests them one after the other on the same batches, then prints a table with
one row per model. `ms_per_frame` is the average time to predict one test frame, without loading it. Each model has its
own checkpoint and wandb run; one that has done fewer epochs catches up first. `loss` and `track_loss` depend on the
criterion, so compare models with different criteria by the other columns.

A model is a class such as `DetectorBaseline` in `src/models/detector_baseline/detector_baseline.py` that takes the device to run on, with its network in `net`.
Its `predict(batch)` takes a `DataLoader` batch and returns a `PredictionBatch`; `PredictionModel` provides `train` and
`eval`. The criterion is `nll` (Gaussian likelihood, trains position and covariance) `mse` (position only) or `detection` (no loss on the
position, only `detection_loss`, `box_loss` and `distance_loss`). Each model has a `default_criterion`: `nll`, but
`detection` for the detectors. `--criterion` sets one for all models; with `detection`, the filter of `model0` stays
untrained. Override `extra_losses` to add losses of your own to the criterion, as `model0` does for detection.

### Comparing detectors

```sh
python src/experiment.py --model detector_baseline yolox detr rtdetr --criterion detection --sets 2
```

Trains each model on the same batches with its detection losses alone, and prints one row per model after every epoch.
Nothing is tracked: each frame is judged by itself.

| Model | How it finds the bird |
|---|---|
| `detector_baseline` | small CNN that gives a heat map; the box is centred on its peak |
| `yolox` | larger CNN; every cell of three scales gives a box and a score |
| `detr` | CNN and transformer; learned queries look at the whole image. Finds nothing for its first several hundred steps; weak on small objects |
| `rtdetr` | CNN and transformer; queries start at the best places in the image and refine their box in steps |

The last three are compact versions written for this benchmark (`src/models/boxes.py` holds what they share). They start
from random weights, as the baseline does, so the results say nothing about the published, pretrained networks.

Compare them by the first columns, which are measured the same way for every model on the held-out flight:

- `ap50`: average precision, where a detection is right if it overlaps the bird by at least .5 (IoU). Finding the bird,
  and being less sure where there is none, both raise it. Needs no confidence threshold.
- `ap`: the mean over overlaps of .5, .55, ... .95, so it also rewards tight boxes.
- `iou`: mean overlap in the frames that show the bird, however sure the model is.
- `ms_per_frame`: time to predict one frame.

Lost frames do not count, and a bird that is less than 15% visible counts as not there. Do not compare `loss`,
`detection_loss` or `box_loss`: each model defines its own. `distance_loss` and `error_m` judge the distance, which the
detectors also estimate. For the last three it is learned apart and cannot affect their boxes. wandb has the same
numbers under `test/`.

Two sets of whole flights are about 180 training steps per epoch, so give `detr` at least ten epochs before judging it.
`--sets 2` uses the first two of the sets that the default of 100 would render, so more can be added later. `--frames`
must stay the same for flights that are already rendered. To add a detector, inherit from `BoxModel` in
`src/models/boxes.py`; the folder `my_detector` must hold `my_detector.py` with the class `MyDetector`.

