"""Pick each part in the MuJoCo bench and score it against ground truth.

    sim/up.sh && uv run python tests/sim_pick_eval.py [colour ...] [--trials N]

The skills only see the wrist camera and arm state. Ground truth (objects.json) is read
here, for scoring only. Parts are reset before every pick.
"""

import asyncio
import json
import math
import os
import re
import time
from pathlib import Path

import cyclopts

from skills.arm import Arm
from skills.calibration import Calibration
from skills.pick import pick
from skills.vision import colour_detector

SIM_DIR = Path(os.environ.get("SIM_DIR", "/tmp/bm-sim"))
# colour -> (body name, half height of the part)
PARTS = {
    "yellow": ("yellow_motor", 0.0125),
    "blue": ("blue_wheel", 0.013),
    "red": ("red_ball", 0.016),
    "green": ("green_driver", 0.007),
    "magenta": ("magenta_cube", 0.0125),
    "cyan": ("cyan_base", 0.01),
}

LOCATED = re.compile(r"located \((-?\d+), (-?\d+)\) mm, top (-?\d+) mm")

app = cyclopts.App(help=__doc__)


def truth(body: str) -> list[float]:
    return json.loads((SIM_DIR / "objects.json").read_text())["objects"][body]["position"]


async def reset_parts() -> None:
    (SIM_DIR / "reset").touch()
    await asyncio.sleep(1.5)


@app.default
async def main(
    *colours: str,
    trials: int = 1,
    attempts: int = 3,
    verbose: bool = True,
    calibration: Path | None = None,
) -> None:
    camera = Calibration.load(calibration) if calibration else None
    print("height from", f"calibration {calibration}" if camera else "wrist tilt")
    rows = []
    async with Arm.connect("pick-eval", wrist_camera="sim_wrist") as arm:
        for colour in colours or tuple(PARTS)[:5]:
            body, half = PARTS[colour]
            for trial in range(trials):
                await arm.home()
                await arm.open(0.6)
                await reset_parts()
                start = truth(body)
                print(f"\n=== {body} trial {trial + 1} ===")
                began = time.monotonic()
                looks: list[tuple[float, float, float]] = []

                def log(message: str, body: str = body, half: float = half) -> None:
                    if verbose:
                        print(message)
                    found = LOCATED.match(message)
                    if found:  # compare with where the part is right now
                        x, y, z = (float(v) for v in found.groups())
                        now = truth(body)
                        looks.append(
                            (
                                math.dist((x, y), (now[0] * 1000, now[1] * 1000)),
                                z - (now[2] + half) * 1000,
                                math.dist(now[:2], start[:2]) * 1000,
                            )
                        )

                result = await pick(
                    arm, colour_detector(colour), attempts=attempts, log=log, calibration=camera
                )
                seconds = time.monotonic() - began
                await asyncio.sleep(0.5)
                lifted = truth(body)[2] - start[2]
                ok = lifted > 0.03
                # Errors from the first look; "pushed" is how far earlier tries moved it.
                error_xy, error_z = looks[0][:2] if looks else (math.nan, math.nan)
                pushed = looks[-1][2] if looks else math.nan
                rows.append(
                    (body, ok, result.success, error_xy, error_z, pushed, len(looks), seconds, result.reason)
                )
                print(f"truth: lifted {lifted * 1000:.0f} mm -> {'PICKED' if ok else 'FAILED'}")
                if result.success:  # put it back down before the next reset
                    await arm.open(0.7)

    print(f"\n{'part':14s} picked claimed xy err  z err pushed looks   time  reason")
    for body, ok, claimed, error_xy, error_z, pushed, looks, seconds, reason in rows:
        print(
            f"{body:14s} {ok!s:6s} {claimed!s:7s} {error_xy:5.1f} {error_z:6.1f} {pushed:6.1f}"
            f" {looks:5d} {seconds:5.1f}s  {reason[:60]}"
        )
    print(f"{sum(r[1] for r in rows)}/{len(rows)} picked")


if __name__ == "__main__":
    app()
