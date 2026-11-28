"""Deliver parts into the stand-in hand (a bowl held rigidly in the air) at several heights.

    uv run python tests/sim_place_eval.py     # once: maps markers and bins
    uv run python tests/sim_deliver_eval.py [part ...]

The part is "pointed at" by projecting its true position into the scene camera (a stand-in
for Gemini). The hand is found by the scene camera itself: the skin-coloured region's
centre, mapped through the homography by the skill.
"""

import asyncio
import json
import math

from sim_place_eval import CALIBRATION, MAP, SIM, project

from skills.arm import Arm
from skills.calibration import Calibration
from skills.deliver import deliver_part
from skills.pick import PickResult
from skills.scene_map import SceneMap
from skills.vision import find_blob, skin_detector

# Bowl base positions (x, y, z): on the table, then held up to 5 cm in the air. Higher hands
# are out of scope: the arm can barely reach above them.
HANDS = [(0.24, -0.16, 0.0), (0.27, -0.17, 0.03), (0.21, -0.15, 0.05)]
PARTS = ["yellow_motor", "red_ball", "blue_wheel"]
OFF_STAGE = (1.5, 0.0, 0.0)


def truth() -> dict:
    return json.loads((SIM / "objects.json").read_text())


async def place_hand(position: tuple[float, float, float]) -> None:
    (SIM / "hand.json").write_text(json.dumps({"position": list(position)}))
    await asyncio.sleep(0.5)


async def main(parts: list[str]) -> None:
    scene, camera = SceneMap.load(MAP), Calibration.load(CALIBRATION)
    rows = []
    async with Arm.connect("deliver-eval", wrist_camera="sim_wrist") as arm:
        for hand in HANDS:
            for body in parts:
                await arm.home()
                await arm.open(0.6)
                await place_hand(hand)
                (SIM / "reset").touch()
                await asyncio.sleep(1.5)
                print(f"\n=== {body} -> hand at {tuple(round(v * 1000) for v in hand)} mm")
                part = truth()["objects"][body]["position"]
                image = await arm.frame(scene.camera)
                bowl = find_blob(image, skin_detector, min_area=200)
                if bowl is None:
                    rows.append((body, hand, False, False, "scene camera: no hand found"))
                    continue
                try:
                    result = await deliver_part(
                        arm, camera, scene, project(tuple(part)), tuple(bowl.centre)
                    )
                except Exception as error:  # noqa: BLE001 - report and carry on
                    result = PickResult(False, f"error: {error}")
                    await arm.stop()
                await asyncio.sleep(1.0)
                x, y, z = truth()["objects"][body]["position"]
                in_bowl = math.dist((x, y), hand[:2]) < 0.035 and hand[2] < z < hand[2] + 0.05
                rows.append((body, hand, result.success, in_bowl, result.reason))
                print(f"--> {'IN THE HAND' if in_bowl else 'not in the hand'}; skill said: {result.reason}", flush=True)
        await place_hand(OFF_STAGE)
    print(f"\n{'part':14s} {'hand (mm)':16s} claimed in-bowl  reason")
    for body, hand, claimed, in_bowl, reason in rows:
        where = "(" + ", ".join(f"{v * 1000:.0f}" for v in hand) + ")"
        print(f"{body:14s} {where:16s} {claimed!s:7s} {in_bowl!s:7s}  {reason[:60]}")
    print(f"{sum(r[3] for r in rows)}/{len(rows)} in the hand, "
          f"{sum(r[2] and not r[3] for r in rows)} false successes")


if __name__ == "__main__":
    import sys

    asyncio.run(main(sys.argv[1:] or PARTS))
