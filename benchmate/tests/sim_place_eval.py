"""Map the sim's slanted camera, then pick parts and place them in bins, scored on truth.

    sim/up.sh && uv run python tests/sim_place_eval.py          (needs the sim calibration)

"Clicks" are made by projecting each tray's true table centre into the scene camera.
"""

import asyncio
import json
import math
import subprocess
from pathlib import Path

import numpy as np

from skills.arm import Arm
from skills.calibration import Calibration
from skills.pick import pick
from skills.place import place_in_bin
from skills.scene_map import SceneMap
from skills.vision import colour_detector

ROOT = Path(__file__).resolve().parents[1]
SIM = Path("/tmp/bm-sim")
MAP = ROOT / "config/sim_scene_map.json"
CALIBRATION = ROOT / "config/sim_wrist_camera.json"
TRUE_BINS = {"motors": (0.11, 0.19), "wheels": (0.20, 0.19), "tools": (0.29, 0.19)}
TRUE_MARKERS = {10: (0.165, 0.115), 11: (0.345, 0.115), 12: (0.345, -0.135), 13: (0.165, -0.115)}
JOBS = [("yellow", "yellow_motor", "motors"), ("red", "red_ball", "wheels"), ("magenta", "magenta_cube", "tools")]


def project(point: tuple[float, float, float]) -> tuple[float, float]:
    """The overhead camera of sim/scene.xml."""
    position = np.array([0.58, -0.20, 0.38])
    x, y = np.array([0.5547, 0.8321, 0.0]), np.array([-0.5756, 0.3838, 0.7221])
    z = np.cross(x, y)
    relative = np.array(point) - position
    focal = 240 / math.tan(math.radians(25))
    depth = -relative @ z
    return 320 + focal * (relative @ x) / depth, 240 - focal * (relative @ y) / depth


def script(*arguments: str) -> None:
    subprocess.run(["uv", "run", "python", "scripts/map_scene.py", *arguments], cwd=ROOT, check=True, timeout=200)


async def main() -> None:
    script("markers", "--wrist-camera", "sim_wrist", "--scene-camera", "sim_overhead",
           "--calibration", str(CALIBRATION), "--out", str(MAP))
    for i, corners in SceneMap.load(MAP).markers.items():
        print(f"  marker {i} error vs truth: {math.dist(corners.mean(0), TRUE_MARKERS[i]) * 1000:.1f} mm")
    clicks = [f"{n}={u:.0f},{v:.0f}" for n, (x, y) in TRUE_BINS.items() for u, v in [project((x, y, 0.0))]]
    (SIM / "reset").touch()
    script("bins", "--at", *clicks, "--out", str(MAP))
    scene = SceneMap.load(MAP)
    for name, centre in TRUE_BINS.items():
        target = scene.bin(name)
        print(f"  bin {name} error vs truth: {math.dist((target.x, target.y), centre) * 1000:.1f} mm")

    camera = Calibration.load(CALIBRATION)
    rows = []
    async with Arm.connect("place-eval", wrist_camera="sim_wrist") as arm:
        await arm.home()
        (SIM / "reset").touch()
        await asyncio.sleep(1.5)
        for colour, body, bin_name in JOBS:
            print(f"\n=== {body} -> {bin_name}")
            picked = await pick(arm, colour_detector(colour), calibration=camera)
            placed = picked.success and await place_in_bin(arm, scene.bin(bin_name))
            await arm.home()
            await asyncio.sleep(1.0)
            x, y, z = json.loads((SIM / "objects.json").read_text())["objects"][body]["position"]
            bx, by = TRUE_BINS[bin_name]
            inside = abs(x - bx) < 0.036 and abs(y - by) < 0.031
            rows.append((body, bin_name, picked.success, placed, inside, (x - bx) * 1000, (y - by) * 1000))
    print(f"\n{'part':14s} {'bin':7s} picked placed in-bin  offset from centre (mm)")
    for body, name, picked, placed, inside, dx, dy in rows:
        print(f"{body:14s} {name:7s} {picked!s:6s} {placed!s:6s} {inside!s:6s}  ({dx:.0f}, {dy:.0f})")


if __name__ == "__main__":
    asyncio.run(main())
