"""Stream A end to end on the MuJoCo bench, with no model calls.

    sim/up.sh && uv run python tests/sim_orchestrator.py

The rules planner gets its "detections" from the sim's ground truth (/tmp/bm-sim/objects.json,
projected into the overhead image): test harness only, the app never reads that file. Checks:
turn 0 -> agree -> sort; a STOP during the first pick really freezes the simulated arm (the
motion gate) and "continue" resumes it; everything ends in its bin.
"""

import asyncio
import json
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from sim_place_eval import SIM, project  # noqa: E402

from app.contracts import EventType, Phase  # noqa: E402
from app.main import load_settings, session  # noqa: E402

BODIES = {"yellow_motor": "motor", "blue_wheel": "wheel"}
STATION = "http://127.0.0.1:8792/state"


def truth() -> dict:
    return json.loads((SIM / "objects.json").read_text())["objects"]


def oracle_detections(width: int = 640, height: int = 480, half: int = 14) -> list[dict]:
    found = []
    for body, kind in BODIES.items():
        u, v = project(tuple(truth()[body]["position"]))
        found.append({"kind": kind, "box_2d": [round((v - half) / height * 1000), round((u - half) / width * 1000),
                                               round((v + half) / height * 1000), round((u + half) / width * 1000)]})
    return found


def joints() -> list[float]:
    with urllib.request.urlopen(STATION, timeout=3) as response:
        return json.loads(response.read())["arms"][0]["measured_joints"]


async def until(predicate, timeout: float, what: str) -> None:
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() > deadline:
            raise SystemExit(f"FAIL: timed out waiting for {what}")
        await asyncio.sleep(0.05)


async def main() -> None:
    (SIM / "hand.json").write_text(json.dumps({"position": [1.5, 0.0, 0.0]}))  # hand out of the way
    (SIM / "reset").touch()
    await asyncio.sleep(1.5)
    settings = load_settings()
    data = Path(tempfile.mkdtemp(prefix="bm-sim-orch-"))
    async with session(settings, "sim", "fake", data_dir=data) as s:
        s.planner.detect_fn = oracle_detections
        o = s.orchestrator
        tasks = [asyncio.create_task(o.run()), asyncio.create_task(s.safety.run())]
        try:
            await until(lambda: o.contract["robot_scope"], 20, "turn 0")
            print("inventory:", [(i.id, i.box_2d) for i in s.world.items()])
            await o.on_command("agree", "button")
            await until(lambda: o.bench_lock.locked(), 20, "the first skill to start")
            await asyncio.sleep(3.0)  # mid-pick
            started = time.monotonic()
            await o.on_command("stop", "button")
            stop_ms = (time.monotonic() - started) * 1000
            await asyncio.sleep(1.0)  # let the brake settle
            before = joints()
            await asyncio.sleep(3.0)
            after = joints()
            drift = max(abs(a - b) for a, b in zip(before, after, strict=True))
            print(f"STOP: on_command returned in {stop_ms:.0f} ms; joint drift over 3 s while held: {drift:.4f} rad")
            ok_stop = stop_ms < 500 and drift < 0.01 and o.phase == Phase.PAUSED
            await o.on_command("continue", "button")
            await until(lambda: o.phase == Phase.DONE, 300, "sorting to finish")
        finally:
            o.stop_loop()
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
        results = [e.payload for e in s.bus.history if e.type == EventType.SKILL and e.payload["phase"] == "result"]
        for r in results:
            print(f"  {r['tool']:14s} {r['args'].get('label') or r['args'].get('bin') or '':10s} -> {r['result']['code']:12s} "
                  f"{r['ms'] / 1000:5.1f} s{'  interrupted' if r.get('interrupted') else ''}")
        statuses = {i.id: i.status for i in s.world.items()}
        print("inventory:", statuses)
        print("model calls:", s.planner.calls)
    (SIM / "reset").touch()
    sorted_ok = statuses == {"motor_01": "sorted:motors", "wheel_01": "sorted:wheels"}
    print("PASS" if ok_stop and sorted_ok else f"FAIL: stop_ok={ok_stop} sorted_ok={sorted_ok}")
    raise SystemExit(0 if ok_stop and sorted_ok else 1)


if __name__ == "__main__":
    asyncio.run(main())
