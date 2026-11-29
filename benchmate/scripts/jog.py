"""Move the arm by typing commands (millimetres and degrees).

    uv run python scripts/jog.py              # real arm      --sim for the simulator

    to 200 0 100 [yaw]   tool to x y z (fingers down, tilted if needed)
    x 20 | y -10 | z 15  move by that many mm
    yaw 30 | tilt 10     rotate the jaws / tip the fingers outward
    along 20             advance along the finger direction (negative retracts)
    grip 0.5 | open | close
    joint 4 10           turn joint 1-5 by degrees
    pose | joints | home | rest | help | quit
Ctrl+C stops the arm. On quit the arm stays where it is, holding.
On connecting, an arm resting on the table first flexes its wrist up a little.
"""

import asyncio
import math

import cyclopts

from skills.arm import Arm

app = cyclopts.App(help=__doc__)


@app.default
async def main(*, sim: bool = False, speed: float = 0.6) -> None:
    camera = "sim_wrist" if sim else "wrist"
    async with Arm.connect("jog", wrist_camera=camera, speed=speed, park_on_exit=False) as arm:
        print(__doc__)
        while True:
            try:
                words = (await asyncio.to_thread(input, "jog> ")).split()
                if not words:
                    continue
                command, values = words[0], [float(w) for w in words[1:]]
                match command:
                    case "quit" | "q":
                        return
                    case "help":
                        print(__doc__)
                        continue
                    case "pose":
                        print(await arm.pose())
                        continue
                    case "joints":
                        q = (await arm.station.arm(arm.name).state()).measured_joints
                        print([round(math.degrees(v), 1) for v in q])
                        continue
                    case "to":
                        yaw = math.radians(values[3]) if len(values) > 3 else None
                        result = await arm.move_to(*(v / 1000 for v in values[:3]), yaw)
                    case "x" | "y" | "z":
                        result = await arm.move_delta(**{f"d{command}": values[0] / 1000})
                    case "yaw":
                        result = await arm.rotate_delta(math.radians(values[0]))
                    case "tilt":
                        result = await arm.rotate_delta(dtilt=math.radians(values[0]))
                    case "along":
                        result = await arm.move_along_tool(values[0] / 1000)
                    case "grip":
                        result = await arm.gripper(values[0])
                    case "open":
                        result = await arm.open()
                    case "close":
                        result = await arm.close()
                    case "joint":
                        q = list((await arm.station.arm(arm.name).state()).measured_joints)
                        q[int(values[0]) - 1] += math.radians(values[1])
                        moved = await arm.lease.arm(arm.name).move_to_joints(q, max_joint_speed=speed)
                        print(moved.outcome, moved.detail or "")
                        continue
                    case "home":
                        result = await arm.home()
                    case "rest":
                        result = await arm.rest()
                    case _:
                        print("unknown command; type help")
                        continue
                print(result)
            except (ValueError, IndexError, TypeError) as error:
                print(f"could not run that: {error}")
            except (KeyboardInterrupt, asyncio.CancelledError):
                await arm.stop()
                raise


if __name__ == "__main__":
    app()
