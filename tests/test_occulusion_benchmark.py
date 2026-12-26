import json
import numpy as np
from src.occulusion_benchmark import DataLoader
from util import observe


def test_loader_gives_the_bird_position_and_camera_pose_of_each_frame(tmp_path):
    run = observe("bird_flyby", 5).save(tmp_path / "bird_flyby", log=None, aux=False)
    batch = next(iter(DataLoader(tmp_path, batch=2, clip=4, stride=1, shuffle=False)))
    assert batch["position"].shape == batch["camera_position"].shape == (2, 4, 3)
    assert batch["camera_rotation"].shape == (2, 4, 3, 3)
    assert all(batch[k].dtype == np.float32 for k in ("position", "camera_position", "camera_rotation"))

    rows = [json.loads(line) for line in (run / "truth" / "visible.jsonl").read_text().splitlines()]
    birds = [r["targets"][0] for r in rows]
    for b in range(2):      # clip b starts at frame b
        assert np.allclose(batch["position"][b], [q["position"] for q in birds[b:b + 4]])

    # the formula in the DataLoader docstring puts the bird where the image shows it
    right, down, forward = np.moveaxis(np.einsum("btji,btj->bti", batch["camera_rotation"],
                                                 batch["position"] - batch["camera_position"]), -1, 0)
    c = json.loads((run / "sensor" / "calibration.json").read_text())["visible"]
    pixel = np.stack([right / forward * c["fx"] + c["cx"], down / forward * c["fy"] + c["cy"]], -1)
    centre = np.array([[q["center_px"] for q in birds[b:b + 4]] for b in range(2)])
    assert (forward > 0).all()
    # lens distortion is ignored and the pose is for the middle row, so allow a few mrad
    assert np.abs(pixel - centre).max() < 5e-3 * c["fx"]

