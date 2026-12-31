import json
import pytest
from src.interface import Observation
from util import observe


def test_detections_from_whole_and_cut_off_checkpoints_reach_the_viewer(tmp_path):
    torch = pytest.importorskip("torch")
    from src.detections import add_detections, load_weights
    from src.experiment import get_model, save_checkpoint
    run = observe("bird_flyby", 3).save(tmp_path / "bird_flyby", log=None, aux=False)
    model = get_model("model0", "cpu")
    opt = torch.optim.Adam(model.net.parameters())
    sum(p.sum() for p in model.net.parameters()).backward()
    opt.step()      # so that optimiser state follows the weights, as after training
    whole = tmp_path / "checkpoint.pt"
    save_checkpoint(whole, model, opt, 7, "id")
    data = whole.read_bytes()
    cut, short = tmp_path / "cut.pt", tmp_path / "short.pt"
    cut.write_bytes(data[:int(len(data) * .55)])
    short.write_bytes(data[:int(len(data) * .2)])
    for file in (whole, cut):
        weights, epoch = load_weights(file)
        assert epoch == 7 and all(torch.equal(v, weights[k]) for k, v in model.net.state_dict().items())
    with pytest.raises(SystemExit, match="copy it again"):
        load_weights(short)

    [(_, scores)] = add_detections([run], checkpoint=cut, device="cpu")
    frames = json.loads((run / "results" / "visible_model0_0.json").read_text())["frames"]
    assert scores["epoch"] == 7 and all(0 <= f["score"] <= 1 for f in frames)
    assert len(frames) == len(list((run / "sensor" / "visible").glob("*.png")))
    assert '"visible_model0_0"' in Observation.write_viewer(run).read_text()

