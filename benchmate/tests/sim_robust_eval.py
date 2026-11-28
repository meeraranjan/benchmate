"""Point-based picking, several trials per part, scored on sim truth.

    uv run python tests/sim_robust_eval.py [--trials 3] [part ...]

Each trial: reset the parts, "point" at the part (its true position projected into the
scene camera, standing in for Gemini), pick it, check it really left the table, drop it.
"""

import asyncio
import json
import math
import time

import cyclopts
from sim_place_eval import CALIBRATION, MAP, SIM, project

from skills.arm import Arm
from skills.calibration import Calibration
from skills.point_pick import pick_at
from skills.scene_map import SceneMap

# The pen (green_driver) is out of the scene for now: it slips out of the grip.
PARTS = ["yellow_motor", "blue_wheel", "red_ball", "magenta_cube"]
app = cyclopts.App(help=__doc__)


def truth(body: str) -> list[float]:
    return json.loads((SIM / "objects.json").read_text())["objects"][body]["position"]


@app.default
async def main(*parts: str, trials: int = 3, verbose: bool = False, hold_seconds: float = 0.0) -> None:
    scene, camera = SceneMap.load(MAP), Calibration.load(CALIBRATION)
    results: dict[str, list[tuple[bool, bool, float, str]]] = {}
    async with Arm.connect("robust-eval", wrist_camera="sim_wrist") as arm:
        for body in parts or PARTS:
            for trial in range(trials):
                await arm.home()
                await arm.open(0.6)
                (SIM / "reset").touch()
                await asyncio.sleep(1.5)
                start = truth(body)
                began = time.monotonic()
                result = await pick_at(
                    arm, camera, scene, project(tuple(start)),
                    log=print if verbose else (lambda _: None),
                )
                seconds = time.monotonic() - began
                # Keep holding before scoring: a weak grip shows up as a slow drop.
                await asyncio.sleep(0.5 + hold_seconds)
                now, tool = truth(body), await arm.pose()
                # Held: off the table and right at the gripper (a pushed part can end up
                # higher, resting on another one).
                lifted = now[2] - start[2] > 0.03 and math.dist(now, (tool.x, tool.y, tool.z)) < 0.05
                results.setdefault(body, []).append((lifted, result.success, seconds, result.reason))
                print(f"{body} trial {trial + 1}: {'PICKED' if lifted else 'failed'}"
                      f" (skill said {result.reason}, {seconds:.0f}s)", flush=True)
                await arm.open(0.7)
    print(f"\n{'part':14s} picked  false-success  mean time  reasons")
    total = 0
    for body, rows in results.items():
        picked = sum(r[0] for r in rows)
        total += picked
        false_ok = sum(r[1] and not r[0] for r in rows)
        reasons = sorted({r[3] for r in rows if not r[0]})
        print(f"{body:14s} {picked}/{len(rows):<5d} {false_ok:<14d} {sum(r[2] for r in rows) / len(rows):6.0f}s   {'; '.join(reasons)[:70]}")
    print(f"total {total}/{sum(len(r) for r in results.values())}")


if __name__ == "__main__":
    app()
