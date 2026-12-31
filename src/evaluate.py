"""Scores tracker output against renderer truth."""
import json
from pathlib import Path
import numpy as np
from .track import load_tracker, run_tracker

HIDDEN = .15   # below this visible fraction the right answer is "not visible"


def load_truth(run, sensor):
    return [json.loads(x) for x in open(Path(run) / "truth" / f"{sensor}.jsonl")]


def iou(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    area = lambda q: (q[2] - q[0]) * (q[3] - q[1])
    return w * h / (area(a) + area(b) - w * h)


def average_precision(ious, confidence, shown, least=.5):
    """Area under the precision-recall curve of one detection per frame, 0 to 1. Needs no confidence threshold, so
    models whose confidences mean different things can be compared.

    ious: overlap with the bird; confidence: of the detection; shown: whether there is a bird to find. A detection is
    right if there is one and it overlaps it by `least`."""
    if not shown.any():
        return float("nan")
    order = np.argsort(-confidence, kind="stable")
    right = (shown & (ious >= least))[order]
    precision = np.cumsum(right) / np.arange(1, len(right) + 1)
    precision = np.maximum.accumulate(precision[::-1])[::-1]    # the best to be had at this recall or more
    return float(precision[right].sum() / shown.sum())


def first_clear(truth, target):
    for f in truth:
        t = f["targets"][target]
        if f["delivered"] and t["visibility"] > .85 and not t["truncated"] and t["visible_px"] >= 4:  # 2 x 2 px at 1 km
            return f["frame"], t["bbox_visible"]
    return None


def evaluate(run, sensor, tracker="ncc", target=0, save=True):
    truth = load_truth(run, sensor)
    seed = first_clear(truth, target)
    if seed is None:
        return dict(sensor=sensor, tracker=tracker, target=target, error="target never clearly visible")
    est = run_tracker(load_tracker(tracker)(), run, sensor, *seed)
    summary, rows = score_boxes(truth, est, target)
    res = dict(sensor=sensor, tracker=tracker, target=target, start_frame=seed[0], **summary)
    if save:
        save_results(run, res, rows)
    return res


def score_boxes(truth, est, target=0):
    """est: {frame: (box or None, score)} -> (summary, one row per frame in est)."""
    seed = first_clear(truth, target)
    ious, errs, hidden, false_alarm, rows = [], [], 0, 0, []
    for f in truth:
        if f["frame"] not in est:
            continue
        t, (box, score) = f["targets"][target], est[f["frame"]]
        row = dict(frame=f["frame"], box=box, score=score, iou=None, err=None)
        if t["bbox_visible"] is None or t["visibility"] < HIDDEN:
            hidden += 1
            false_alarm += box is not None
        else:
            ref = t["bbox_amodal"]
            row["iou"] = iou(box, ref) if box else 0.0
            ious.append(row["iou"])
            if box:
                row["err"] = float(np.hypot((box[0]+box[2]-ref[0]-ref[2]) / 2, (box[1]+box[3]-ref[1]-ref[3]) / 2))
                errs.append(row["err"])
        rows.append(row)
    ious = np.array(ious)
    diag = float(np.hypot(seed[1][2] - seed[1][0], seed[1][3] - seed[1][1])) if seed else None
    ok = np.flatnonzero(ious >= .3)
    res = dict(
        frames_scored=len(ious),
        auc=float(np.mean([(ious > q).mean() for q in np.linspace(0, 1, 21)])) if len(ious) else None,
        success_50=float((ious >= .5).mean()) if len(ious) else None,
        reported=len(errs) / len(ious) if len(ious) else None,
        median_err_px=float(np.median(errs)) if errs else None,
        median_err_rel=float(np.median(errs)) / diag if errs and diag else None,
        tracked_until=float((ok[-1] + 1) / len(ious)) if len(ok) else 0.0,
        hidden_frames=hidden, hidden_false_reports=false_alarm)
    return res, rows


def save_results(run, summary, rows):
    """Saves boxes where the viewer finds them."""
    d = Path(run) / "results"
    d.mkdir(exist_ok=True)
    name = f"{summary['sensor']}_{summary['tracker'].replace(':', '.')}_{summary['target']}.json"
    (d / name).write_text(json.dumps(dict(summary=summary, frames=rows)))


def table(rows, label="run"):
    cols = [(label, 34), ("sensor", 10), ("tracker", 8), ("tgt", 4), ("AUC", 6), ("IoU>.5", 7), ("report", 7),
            ("err px", 7), ("err/size", 9), ("hidden", 7), ("false", 6)]
    line = "".join(n.ljust(w) for n, w in cols)
    print(line + "\n" + "-" * len(line))
    fmt = lambda v, p: "-" if v is None else f"{v:.{p}f}"
    for lab, r in rows:
        if "error" in r:
            print(lab.ljust(34) + r["sensor"].ljust(10) + r["tracker"].ljust(8) + f"{r['target']:<4}" + r["error"])
            continue
        vals = [lab, r["sensor"], r["tracker"][:7], str(r["target"]), fmt(r["auc"], 2), fmt(r["success_50"], 2),
                fmt(r["reported"], 2), fmt(r["median_err_px"], 1), fmt(r["median_err_rel"], 3),
                str(r["hidden_frames"]), str(r["hidden_false_reports"])]
        print("".join(v.ljust(w) for v, (_, w) in zip(vals, cols)))
