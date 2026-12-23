import argparse
import json
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import cv2
from .evaluate import evaluate, load_truth, table
from .export import export_images
from .scenarios import SCENARIOS
from .sensors import ARTIFACTS
from .simulate import simulate
from .viewer import write_viewer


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


def score(run, trackers):
    rows = []
    cfg = json.load(open(Path(run) / "truth" / "run.json"))
    for s in cfg["sensors"]:
        for k in range(len(load_truth(run, s)[0]["targets"])):
            rows += [evaluate(run, s, tr, k) for tr in trackers]
    return rows


def _job(job):
    label, kw, trackers = job
    simulate(log=None, **kw)
    rows = score(kw["out"], trackers)
    write_viewer(kw["out"])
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


def main():
    ap = argparse.ArgumentParser(prog="p1sim", description="Passive-sensing 3D simulator and tracking benchmark")
    sub = ap.add_subparsers(dest="cmd", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--seed", type=int, default=0)
    common.add_argument("--frames", type=int)
    common.add_argument("--set", action="append", metavar="GROUP.KEY=VALUE", help="e.g. env.cn2=2e-12, thermal.netd_k=0.1")
    common.add_argument("--tracker", action="append", help="ncc, static or module:Class (repeatable)")
    p = sub.add_parser("run", parents=[common], help="simulate one scenario, score it, write the viewer")
    p.add_argument("scenario", choices=SCENARIOS)
    p.add_argument("--out")
    p.add_argument("--artifacts", default="all", help="all, none, a list, or removals: --artifacts=-noise,-haze")
    p.add_argument("--sensors", default="visible,thermal")
    p.add_argument("--raw", action="store_true", help="also save 16-bit sensor counts")
    p.add_argument("--no-aux", action="store_true", help="skip depth and mask images")
    p = sub.add_parser("eval", help="score trackers on an existing run")
    p.add_argument("run")
    p.add_argument("--tracker", action="append")
    p = sub.add_parser("images", help="write annotated images for an existing run")
    p.add_argument("run")
    p = sub.add_parser("bench", parents=[common], help="every scenario, clean and degraded")
    p.add_argument("--workers", type=int, default=4)
    p = sub.add_parser("ablate", parents=[common], help="one scenario, removing one artifact at a time")
    p.add_argument("scenario", choices=SCENARIOS)
    p.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    if a.cmd == "images":
        print("images:", export_images(a.run))
        return
    trackers = a.tracker or ["ncc"]

    if a.cmd == "eval":
        table([(Path(a.run).name, r) for r in score(a.run, trackers)])
        print("\nviewer:", write_viewer(a.run))
        return
    kw = dict(seed=a.seed, frames=a.frames, overrides=parse_set(a.set))
    if a.cmd == "run":
        out = a.out or f"runs/{a.scenario}"
        simulate(a.scenario, out, artifacts=parse_artifacts(a.artifacts), sensors=tuple(a.sensors.split(",")),
                 raw=a.raw, aux=not a.no_aux, **kw)
        table([(Path(out).name, r) for r in score(out, trackers)])
        print("\nviewer:", write_viewer(out))
        print("images:", export_images(out, trackers[0].replace(":", ".")))
        return
    if a.cmd == "bench":
        jobs = [(f"{s}/{v}", dict(scenario=s, out=f"runs/bench/{s}_{v}", artifacts=arts, **kw), trackers)
                for s in SCENARIOS for v, arts in (("clean", ()), ("degraded", ARTIFACTS))]
    else:
        sets = [("clean", ()), ("degraded", ARTIFACTS)] + [("no_" + x, tuple(y for y in ARTIFACTS if y != x)) for x in ARTIFACTS]
        jobs = [(f"{a.scenario}/{n}", dict(scenario=a.scenario, out=f"runs/ablate/{a.scenario}_{n}", artifacts=s,
                                           aux=False, **kw), trackers) for n, s in sets]
    batch(jobs, a.workers)

