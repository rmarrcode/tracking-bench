from src.interface import Observation
from src.scenarios import ScenarioConfig, SensorConfig


def configs(name, setup="dual", **over):
    """name: "waypoints" or "waypoints/physics"; setup: "dual" has both camera types; over: {"env.cn2": ..., "visible.samples": ...}"""
    env, cams = {}, {}
    for key, val in over.items():
        group, field = key.split(".")
        (env if group == "env" else cams.setdefault(group, {}))[field] = val
    s = ScenarioConfig.named(*name.split("/"), env=env)
    return s, SensorConfig.named(setup, s, cams)


def build(name, **over):
    """World, {sensor: (camera, settings)}, duration."""
    s, c = configs(name, **over)
    return s.world(), {n: (c.camera(n, s), c.sensors[n]) for n in c.sensors}, s.duration


def observe(name, frames, **over):
    """A short observation with one sub-exposure per frame, for speed."""
    return Observation(*configs(name, **{"visible.samples": 1, "thermal.samples": 1, **over}), frames=frames)

