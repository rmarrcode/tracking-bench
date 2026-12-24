import argparse
import json
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import cv2
from .evaluate import evaluate, load_truth, table
from .interface import Observation, train_and_evaluate
from .models import MODELS
from .scenarios import PHYSICS, SCENARIOS, ScenarioConfig, SensorConfig
from .sensors import ARTIFACTS


def parse_artifacts(text):
    if text in ("all", "none"):
        return ARTIFACTS if text == "all" else ()
    names = [q for q in text.split(",") if q]
    if all(n.startswith("-") for n in names):
        bad = {n[1:] for n in names} - set(ARTIFACTS)
        if bad:
            raise SystemExit(f"unknown artifacts {sorted(bad)}; choose from {', '.join(ARTIFACTS)}")
        return tuple(a for a in ARTIFACTS if "-" + a not in names)
    return tuple(names)


def parse_set(items):
    out = {}
    for q in items or []:
        k, eq, v = q.partition("=")
        if not eq:
            raise SystemExit(f"--set needs group.key=value, got {q!r}")
        out[k] = json.loads(v)
    return out


def configs(scenario, physics, seed, sensors, settings):
    """Scenario and sensor configs from command-line text. settings: {"env.cn2": value, "visible.samples": value}"""
    if sensors.endswith(".json"):
        cams = json.loads(Path(sensors).read_text())
    else:
        cams = {n: dict(type=n) for n in sensors.split(",")}
    env = {}
    for key, val in settings.items():
        group, _, field = key.partition(".")
        if group != "env" and group not in cams:
            raise SystemExit(f"--set {key}: no sensor called {group!r}; choose env or one of {', '.join(cams)}")
        (env if group == "env" else cams[group])[field] = val
    try:
        return ScenarioConfig.named(scenario, physics, seed=seed, env=env), SensorConfig(cams)
    except (KeyError, ValueError) as e:
        raise SystemExit(e.args[0])


def score(run, trackers):
    rows = []
    cfg = json.load(open(Path(run) / "truth" / "run.json"))
    for s in cfg["sensors"]:
        for k in range(len(load_truth(run, s)[0]["targets"])):
            rows += [evaluate(run, s, tr, k) for tr in trackers]
    return rows


def _job(job):
    label, conf, out, aux, kw, trackers = job
    Observation(*configs(*conf), **kw).save(out, aux=aux, log=None)
    rows = score(out, trackers)
    Observation.write_viewer(out)
    return [(label, r) for r in rows]


def _single_thread():
    cv2.setNumThreads(1)


def batch(jobs, workers):
    os.environ["P1SIM_THREADS"] = "1"  # one core per worker process
    rows = []
    with ProcessPoolExecutor(workers, multiprocessing.get_context("spawn"), initializer=_single_thread) as ex:
        for r in ex.map(_job, jobs):
            rows += r
            print("done:", r[0][0], flush=True)
    print()
    table(rows)


def prediction_table(rows):
    print("Position error in metres (median, 90th percentile), then its median along and across the line of sight\n")
    print(f"{'tested on':22}{'model':10}{'answered':10}{'median':8}{'p90':8}{'along':8}{'across':8}")
    for r in rows:
        nums = [r[k] for k in ("median_m", "p90_m", "median_range_m", "median_cross_m")]
        print(f"{r['scenario']:22}{r['model'][:9]:10}{r['answered']:<10.0%}"
              + "".join(f"{'-' if q is None else format(q, '.2f'):8}" for q in nums))


def main():
    ap = argparse.ArgumentParser(prog="python -m src", description="Bird tracking simulator and benchmark")
    sub = ap.add_subparsers(dest="cmd", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--physics", choices=PHYSICS, default="day")
    common.add_argument("--seed", type=int, default=0)
    common.add_argument("--frames", type=int)
    common.add_argument("--sensors", default="visible,thermal", help="types, or a JSON file such as src/configs/sensors/stereo.json")
    common.add_argument("--set", action="append", metavar="GROUP.KEY=VALUE", help="e.g. env.cn2=2e-12, thermal.netd_k=0.1")
    tracked = argparse.ArgumentParser(add_help=False)
    tracked.add_argument("--tracker", action="append", help="ncc, static or module:Class (repeatable)")
    p = sub.add_parser("run", parents=[common, tracked], help="simulate one scenario, score it, write the viewer")
    p.add_argument("scenario", choices=SCENARIOS)
    p.add_argument("--out")
    p.add_argument("--artifacts", default="all", help="all, none, a list, or removals: --artifacts=-noise,-haze")
    p.add_argument("--raw", action="store_true", help="also save 16-bit sensor counts")
    p.add_argument("--no-aux", action="store_true", help="skip depth and mask images")
    p = sub.add_parser("eval", parents=[tracked], help="score trackers on an existing run")
    p.add_argument("run")
    p = sub.add_parser("images", help="write annotated images for an existing run")
    p.add_argument("run")
    p = sub.add_parser("bench", parents=[common, tracked], help="every scenario, clean and degraded")
    p.add_argument("--workers", type=int, default=4)
    p = sub.add_parser("ablate", parents=[common, tracked], help="one scenario, removing one artifact at a time")
    p.add_argument("scenario", choices=SCENARIOS)
    p.add_argument("--workers", type=int, default=4)
    p = sub.add_parser("predict", parents=[common], help="train models on some scenarios, score 3D position on others")
    p.add_argument("--test", nargs="+", choices=SCENARIOS, required=True)
    p.add_argument("--train", nargs="+", choices=SCENARIOS, help="default: every scenario not in --test")
    p.add_argument("--test-physics", choices=PHYSICS, help="default: same as --physics")
    p.add_argument("--model", action="append", help=f"{', '.join(MODELS)} or module:Class (repeatable; default: all)")
    p.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    if a.cmd == "images":
        print("images:", Observation.export_images(a.run))
        return
    if a.cmd == "eval":
        table([(Path(a.run).name, r) for r in score(a.run, a.tracker or ["ncc"])])
        print("\nviewer:", Observation.write_viewer(a.run))
        return
    settings = parse_set(a.set)
    conf = lambda scenario, physics=a.physics: (scenario, physics, a.seed, a.sensors, settings)
    if a.cmd == "predict":
        train = a.train or [s for s in SCENARIOS if s not in a.test]
        if not train or set(train) & set(a.test):
            raise SystemExit("--train and --test must be different scenarios, with at least one of each")
        os.environ["P1SIM_THREADS"] = "1"
        prediction_table(train_and_evaluate(
            a.model or list(MODELS), [configs(*conf(s))[0] for s in train],
            [configs(*conf(s, a.test_physics or a.physics))[0] for s in a.test], configs(*conf(train[0]))[1],
            workers=a.workers, frames=a.frames))
        return
    trackers = a.tracker or ["ncc"]
    if a.cmd == "run":
        o = Observation(*configs(*conf(a.scenario)), artifacts=parse_artifacts(a.artifacts), frames=a.frames)
        out = o.save(a.out or f"runs/{o.scenario.name}", raw=a.raw, aux=not a.no_aux)
        table([(out.name, r) for r in score(out, trackers)])
        print("\nviewer:", o.write_viewer(out))
        print("images:", o.export_images(out, trackers[0].replace(":", ".")))
        return
    if a.cmd == "bench":
        jobs = [(s, v, arts, f"runs/bench/{s}_{a.physics}_{v}", True)
                for s in SCENARIOS for v, arts in (("clean", ()), ("degraded", ARTIFACTS))]
    else:
        sets = [("clean", ()), ("degraded", ARTIFACTS)] + [("no_" + x, tuple(y for y in ARTIFACTS if y != x)) for x in ARTIFACTS]
        jobs = [(a.scenario, n, arts, f"runs/ablate/{a.scenario}_{a.physics}_{n}", False) for n, arts in sets]
    batch([(f"{s}/{v}", conf(s), out, aux, dict(artifacts=arts, frames=a.frames), trackers)
           for s, v, arts, out, aux in jobs], a.workers)

