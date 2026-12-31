"""Runs a trained model on saved runs and stores its detections where the viewer shows them.

    python -m src detections runs/bird_flyby --model model0
"""
import collections
import io
import json
import pickle
import re
import struct
import zlib
from pathlib import Path
import cv2
import numpy as np
from .evaluate import load_truth, save_results, score_boxes
from .experiment import ROOT, get_model, pick_device

SURE = .5       # below this confidence the model says it does not see the bird, and no box is drawn
CHUNK = 32      # frames at a time, to limit memory


def newest_checkpoint(model):
    files = sorted((ROOT / "model_artifacts" / model).glob("*.pt"), key=lambda p: p.stat().st_mtime)
    if not files:
        raise SystemExit(f"no .pt file in {ROOT / 'model_artifacts' / model}; train the model or give --checkpoint")
    return files[-1]


def load_weights(path):
    """(weights, epoch) of a checkpoint. If its end is missing (an interrupted copy) but the weights are whole, they
    are still used: they come before the optimiser state."""
    import torch
    data = Path(path).read_bytes()
    if b"PK\x05\x06" in data[-65557:]:      # the index at the end of a complete file
        saved = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
        return saved["model"], saved["epoch"]
    saved = _read_truncated(data)
    if saved is None or any(v is None for v in saved["model"].values()):
        raise SystemExit(f"{path} is incomplete and its weights cannot be recovered; copy it again")
    print(f"warning: {path} is cut off, probably by an interrupted copy. Its weights are complete and pass their "
          "checksums, so detection works, but training cannot continue from it: copy it again for that")
    return saved["model"], saved["epoch"]


def _read_truncated(data):
    """What torch.save wrote, with None for each tensor that is missing or fails its checksum."""
    import torch
    files = {}
    for head in re.finditer(b"PK\x03\x04", data):
        i = head.start()
        if i + 30 > len(data):
            break
        name, extra = struct.unpack("<HH", data[i + 26:i + 30])
        start = i + 30 + name + extra
        end = data.find(b"PK\x07\x08", start)
        while end >= 0 and end + 12 <= len(data):   # these bytes can also occur inside the data
            crc, size = struct.unpack("<II", data[end + 4:end + 12])
            if size == end - start and zlib.crc32(data[start:end]) == crc:
                files[data[i + 30:i + 30 + name].decode().partition("/")[2]] = data[start:end]
                break
            end = data.find(b"PK\x07\x08", end + 1)

    def tensor(storage, offset, size, stride, *_):
        return None if storage is None else storage[offset:].as_strided(size, stride).clone()

    class Reader(pickle.Unpickler):
        def find_class(self, module, name):         # nothing else is needed, so nothing else can run
            known = {("collections", "OrderedDict"): collections.OrderedDict,
                     ("torch._utils", "_rebuild_tensor_v2"): tensor, ("torch", "FloatStorage"): torch.float32}
            if (module, name) not in known:
                raise pickle.UnpicklingError(f"unexpected {module}.{name}")
            return known[module, name]

        def persistent_load(self, pid):
            raw = files.get(f"data/{pid[2]}")
            return None if raw is None else torch.frombuffer(bytearray(raw), dtype=pid[1])

    return Reader(io.BytesIO(files["data.pkl"])).load() if "data.pkl" in files else None


def detect(model, run, sensor):
    """{frame: (box or None, confidence)} for every delivered frame. The bird's true position is not used."""
    import torch
    rows, out = [r for r in load_truth(run, sensor) if r["delivered"]], {}
    for i in range(0, len(rows), CHUNK):
        part = rows[i:i + CHUNK]
        images = [cv2.imread(str(Path(run) / "sensor" / sensor / f"{r['frame']:06d}.png")) for r in part]
        if any(q is None for q in images):
            raise SystemExit(f"{run} has missing images in sensor/{sensor}")
        batch = dict(image=np.stack(images), delivered=np.ones(len(part), bool), time=np.array([r["t0"] for r in part]),
                     **{k: np.array([r[k] for r in part]) for k in ("camera_position", "camera_rotation")})
        with torch.no_grad():
            found = model.predict({k: v[None] for k, v in batch.items()})
        for r, box, sure in zip(part, found.box[0].tolist(), found.confidence[0].tolist()):
            # the model counts from pixel centres, the saved boxes from pixel edges
            out[r["frame"]] = ([q + .5 for q in box] if sure >= SURE else None, sure)
    return out


def add_detections(runs, name="model0", checkpoint=None, device=None):
    """Writes <run>/results/<sensor>_<name>_0.json for each visible camera. Returns [(run name, scores)]."""
    checkpoint = Path(checkpoint or newest_checkpoint(name))
    weights, epoch = load_weights(checkpoint)
    model = get_model(name, pick_device(device))
    model.net.load_state_dict(weights)
    model.net.eval()
    print(f"{name} from {checkpoint}, epoch {epoch}, on {model.device}")
    scores = []
    for run in map(Path, runs):
        config = json.loads((run / "truth" / "run.json").read_text())["config"]
        for sensor in (s for s, c in config.items() if c["type"] == "visible"):     # all it was trained on
            summary, rows = score_boxes(load_truth(run, sensor), detect(model, run, sensor))
            summary = dict(sensor=sensor, tracker=name, target=0, checkpoint=str(checkpoint), epoch=epoch, **summary)
            save_results(run, summary, rows)
            scores.append((run.name, summary))
    return scores

