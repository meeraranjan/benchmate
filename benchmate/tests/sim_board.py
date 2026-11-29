"""HOLD_BOARD's arm moves on the MuJoCo bench (the hand-over itself needs a person).

    sim/up.sh && uv run python tests/sim_board.py

For each angle: reach_for_board moves out with open jaws, and the board angle given by the arm's
*measured* pose (station state, not the plan) must match the angle asked for. Then grab_board with
nothing between the fingers must report no board (so a missed hand-over is caught), and
release_board + home must complete. A real grab needs a person holding a board: test it on the
real arm (AGENTS.md §8.1).
"""

import asyncio
import math

from skills.api import BenchMate
from skills.board import board_angle


async def main() -> int:
    failures = []
    async with BenchMate.connect(sim=True, log=lambda m: print("  ", m)) as bench:
        for asked in (45, 30, 60):
            ready = await bench.reach_for_board(asked)
            pose = await bench.arm.pose()
            measured = board_angle(pose.x, pose.y, pose.yaw, pose.tilt)
            print(f"reach_for_board({asked}): {ready.code} - {ready.detail}; arm at "
                  f"({pose.x * 1000:.0f}, {pose.y * 1000:.0f}, {pose.z * 1000:.0f}) mm, tilt {math.degrees(pose.tilt):.0f}, "
                  f"yaw {math.degrees(pose.yaw):.0f} -> board would sit at {measured:.1f} deg; jaws {pose.opening:.2f} open")
            if not ready.success or abs(measured - asked) > 4 or (pose.opening or 0) < 0.8:
                failures.append(f"reach {asked}")
            empty = await bench.grab_board()
            print(f"grab_board with no board: {empty.code} - {empty.detail}")
            if empty.success or empty.code != "grasp_failed" or bench.board_held:
                failures.append("an empty grab was taken for a board")
            done = await bench.release_board()
            parked = await bench.home()
            print(f"release_board: {done.code}; home: {parked.code}")
            if not (done.success and parked.success):
                failures.append(f"release/home after {asked}")
    print("PASS" if not failures else "FAIL: " + ", ".join(failures))
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
