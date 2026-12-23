import json
import cv2
import numpy as np
import pytest
from p1sim.evaluate import evaluate, iou, load_truth
from p1sim.simulate import simulate
from p1sim.viewer import write_viewer

FAST = {"visible.samples": 1, "thermal.samples": 1}


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    return simulate("dusk_foxes", tmp_path_factory.mktemp("r") / "a", frames=8, log=None, raw=True,
                    overrides={**FAST, "visible.drop_prob": .3})


def test_same_seed_same_bytes(run, tmp_path):
    again = simulate("dusk_foxes", tmp_path / "b", frames=8, log=None, raw=True,
                     overrides={**FAST, "visible.drop_prob": .3})
    files = sorted(p.relative_to(run) for p in run.glob("sensor/**/*") if p.is_file())
    assert files and all((run / p).read_bytes() == (again / p).read_bytes() for p in files)


def test_dropped_frames_leave_gaps(run):
    truth = load_truth(run, "visible")
    got = [json.loads(x)["frame"] for x in open(run / "sensor/visible.jsonl")]
    assert got == [f["frame"] for f in truth if f["delivered"]] and len(got) < len(truth) == 8


def test_sensor_side_holds_no_truth(run):
    text = (run / "sensor/visible.jsonl").read_text() + (run / "sensor/calibration.json").read_text()
    for word in ("bbox", "range", "position", "visibility", "camera_", "seed", "scenario"):
        assert word not in text


def test_truth_boxes_agree_with_masks_and_depth(run):
    for f in load_truth(run, "thermal"):
        name = f"{f['frame']:06d}.png"
        mask = cv2.imread(str(run / "truth/thermal_mask" / name), -1)
        depth = cv2.imread(str(run / "truth/thermal_depth" / name), -1)
        for t in f["targets"]:
            assert (mask == t["id"]).sum() == t["visible_px"]
            if t["visible_px"] > 20:
                assert abs(np.median(depth[mask == t["id"]]) / 100 - t["range_m"]) < .5


def test_evaluate_and_viewer(run):
    r = evaluate(run, "thermal", "ncc", 0)
    delivered = sum(f["delivered"] for f in load_truth(run, "thermal"))
    assert r["frames_scored"] == delivered - 1 and r["auc"] > .5
    assert "/*DATA*/" not in write_viewer(run).read_text()


def test_refuses_to_overwrite_foreign_directory(tmp_path):
    (tmp_path / "notes.txt").write_text("mine")
    with pytest.raises(FileExistsError):
        simulate("dusk_foxes", tmp_path, frames=1, log=None)
    assert (tmp_path / "notes.txt").exists()


def test_iou():
    assert iou([0, 0, 2, 2], [1, 0, 3, 2]) == pytest.approx(1 / 3) and iou([0, 0, 1, 1], [2, 2, 3, 3]) == 0
