"""The public API against the sim: pick from the pile, place in a bin, deliver to a hand.

    sim/up.sh && uv run python tests/sim_api_smoke.py
"""

import asyncio
import json

from sim_place_eval import SIM, project

from skills.api import BenchMate
from skills.tools import call


def truth(body: str) -> list[float]:
    return json.loads((SIM / "objects.json").read_text())["objects"][body]["position"]


async def main() -> None:
    (SIM / "hand.json").write_text(json.dumps({"position": [0.24, -0.16, 0.0]}))
    (SIM / "reset").touch()
    await asyncio.sleep(1.5)
    async with BenchMate.connect(sim=True, log=lambda _: None) as bench:
        print("bins:", bench.bins())
        u, v = project(tuple(truth("red_ball")))
        image = await bench.scene_frame()
        h, w = image.shape[:2]
        box = [(v - 15) / h * 1000, (u - 15) / w * 1000, (v + 15) / h * 1000, (u + 15) / w * 1000]
        for label, step in [
            ("pick_part (box_2d)", call(bench, "pick_part", {"target": {"box_2d": box}, "label": "ball_01"})),
            ("place_in_bin wheels", call(bench, "place_in_bin", {"bin": "wheels"})),
        ]:
            print(f"{label:24s}", await step)
        await asyncio.sleep(1.0)
        target = {"pixel": list(project(tuple(truth("yellow_motor"))))}
        print(f"{'deliver_to_hand':24s}", await call(bench, "deliver_to_hand", {"target": target, "label": "motor_01"}))
        print("state:", await bench.state())
    (SIM / "hand.json").write_text(json.dumps({"position": [1.5, 0.0, 0.0]}))


if __name__ == "__main__":
    asyncio.run(main())
