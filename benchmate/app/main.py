"""BenchMate: wires every piece into one asyncio process (AGENTS.md §4, §6).

    uv run python -m app.main --mode mock                     # no robot, rules planner, free
    uv run python -m app.main --mode mock --planner gemini    # real Gemini turns (costs credit)
    uv run python -m app.main --mode sim  --planner hybrid    # MuJoCo; Gemini only for detection
    uv run python -m app.main --mode real --planner gemini
    uv run python -m app.main --mode mock --console           # type commands in the terminal

Other streams' modules are used when present and replaced by app/standins.py when not:
app.world_state.WorldState (W2), app.safety.SafetyGate (W2), app.hud.create_app/Bridge (W4),
and BenchMate.hold_motion (W1). Each fallback is logged at startup.
"""

from __future__ import annotations

import asyncio
import importlib
import json
import os
import sys
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cyclopts
import yaml

from app.contracts import EventBus, EventType
from app.orchestrator import Orchestrator
from app.planner import make_planner
from app.standins import NullSafety, SimpleWorld, ensure_motion_gate, mock_detections
from app.task_stack import TaskStack

ROOT = Path(__file__).resolve().parents[1]
MODES = ("mock", "sim", "real")
PLANNERS = ("fake", "gemini", "hybrid")


def load_settings(path: Path = ROOT / "config" / "settings.yaml") -> dict:
    return yaml.safe_load(path.read_text()) or {}


def load_zones(path: Path = ROOT / "config" / "zones.json") -> dict:
    try:
        return json.loads(path.read_text())
    except OSError:
        return {}


def optional(module: str, attr: str) -> Any:
    """`module.attr` if that module exists yet, else None. A bug inside it still raises."""
    try:
        return getattr(importlib.import_module(module), attr)
    except ModuleNotFoundError as error:
        if error.name == module:
            return None
        raise


def safety_settings(settings: dict, mode: str, data_dir: Path) -> dict:
    """Settings for W2's SafetyGate, with this mode's scene map and absolute paths.

    The gate reads `scene_map_path` (default config/scene_map.json); in sim mode the map is
    config/sim_scene_map.json, and without the right map it has no geometry, so no hand could trip it.
    """
    safety = dict(settings.get("safety", {}))
    model = Path(safety.get("hand_model", "models/hand_landmarker.task"))
    safety["hand_model"] = str(model if model.is_absolute() else ROOT / model)
    if mode == "mock":
        # The mock's synthetic scene has no hands to find (fake them with /hand or /debug/hand).
        # Running MediaPipe on it only burns CPU, and one tracker per test hung the test suite.
        safety["hand_model"] = ""
    return {**settings, "safety": safety,
            "scene_map_path": str(ROOT / "config" / ("sim_scene_map.json" if mode == "sim" else "scene_map.json")),
            "safety_dir": str(data_dir / "safety")}


@asynccontextmanager
async def connect_bench(mode: str, log, *, failure_rate: float = 0.0, delay: float = 1.0, seed: int | None = None):
    if mode == "mock":
        from stubs.mock_robot import MockBenchMate

        async with MockBenchMate.connect(failure_rate=failure_rate, delay=delay, seed=seed, log=log) as bench:
            yield bench
    else:
        from skills.api import BenchMate

        async with BenchMate.connect(sim=mode == "sim", log=log) as bench:
            yield bench


@dataclass
class Session:
    bus: EventBus
    bench: Any
    world: Any
    safety: Any
    planner: Any
    stack: TaskStack
    orchestrator: Orchestrator
    fallbacks: list[str]


@asynccontextmanager
async def session(settings: dict, mode: str, planner_kind: str, *, data_dir: Path = ROOT / "data",
                  failure_rate: float = 0.0, delay: float = 1.0, seed: int | None = None):
    """Everything but the HUD, connected and ready; the caller runs the loops."""
    bus = EventBus()
    (data_dir / "safety").mkdir(parents=True, exist_ok=True)
    fallbacks: list[str] = []

    def log(level: str, source: str):
        return lambda text: bus.publish(EventType.LOG, source, {"level": level, "text": str(text)})

    async with connect_bench(mode, log("info", "skills"), failure_rate=failure_rate, delay=delay, seed=seed) as bench:
        if ensure_motion_gate(bench, log=log("warn", "orchestrator")):
            fallbacks.append("motion gate (W1)")
        WorldState = optional("app.world_state", "WorldState")
        if WorldState is None:
            WorldState = SimpleWorld
            fallbacks.append("WorldState (W2)")
        world = WorldState(bus, data_dir / "world_state.json")
        SafetyGate = optional("app.safety", "SafetyGate")
        if SafetyGate is None:
            SafetyGate = NullSafety
            fallbacks.append("SafetyGate (W2): no hand detection, /debug/hand only")
        safety = SafetyGate(bench, bus, world, load_zones(), safety_settings(settings, mode, data_dir))
        if SafetyGate is not NullSafety and optional("skills.hand_tracker", "HandTracker") is None:
            # W2's gate detects hands with W1's skills/hand_tracker.py (on w1-robot until merged).
            fallbacks.append("NO HAND DETECTION: skills/hand_tracker.py (W1) is missing; merge w1-robot")
        detect_fn = (lambda: mock_detections(bench)) if mode == "mock" else None
        if planner_kind == "fake" and mode != "mock":
            fallbacks.append("planner fake outside mock mode: no detector, so the inventory starts empty")
        planner = make_planner(settings, bus, planner_kind, detect_fn)
        if hasattr(planner, "budget") and planner.budget is not None:
            planner.budget.path = data_dir / "usage.json"
        stack = TaskStack(bus, data_dir / "task_stack.json")
        orchestrator = Orchestrator(bench, bus, stack, world, safety, planner, settings)
        for what in fallbacks:
            bus.publish(EventType.LOG, "orchestrator", {"level": "warn", "text": f"stand-in: {what}"})
        yield Session(bus, bench, world, safety, planner, stack, orchestrator, fallbacks)


def make_server(s: Session, settings: dict, mode: str, port: int | None):
    create_app = optional("app.hud", "create_app")
    Bridge = optional("app.hud", "Bridge")
    if create_app is None or Bridge is None:
        return None
    import uvicorn

    bridge = Bridge(
        get_state_fn=s.orchestrator.get_state,
        get_frame_fn=s.safety.latest_jpeg,
        on_command_fn=s.orchestrator.on_command,
        on_resume_fn=s.orchestrator.on_resume,
        on_estop_fn=s.orchestrator.on_estop,
        on_reset_fn=s.orchestrator.on_reset,
        on_debug_hand_fn=s.safety.inject if mode != "real" else None,
    )
    hud = settings.get("hud", {})
    config = uvicorn.Config(create_app(bridge, s.bus), host=hud.get("host", "127.0.0.1"),
                            port=port or int(hud.get("port", 8000)), log_level="warning")
    return uvicorn.Server(config)


async def amain(mode: str, planner_kind: str, *, port: int | None, no_hud: bool, failure_rate: float,
                delay: float, seed: int | None, console: bool = False, verbose: bool = False) -> None:
    settings = load_settings()
    async with session(settings, mode, planner_kind, failure_rate=failure_rate, delay=delay, seed=seed) as s:
        server = None if no_hud else make_server(s, settings, mode, port)
        print(f"BenchMate: mode={mode} planner={planner_kind}")
        for what in s.fallbacks:
            print(f"  stand-in: {what}")
        if server is None and not console:
            print("  no HUD (app/hud.py missing or --no-hud): the loop runs, but nothing can send commands."
                  " Add --console to type them here.")
        elif server is None:
            print("  no HUD (app/hud.py missing or --no-hud): using the console")
        else:
            print(f"  HUD on http://{server.config.host}:{server.config.port}")
        tasks = []
        if console:
            from app.console import Console

            tasks.append(asyncio.create_task(Console(s, mode, verbose=verbose).run(), name="console"))
        tasks += [asyncio.create_task(s.safety.run(), name="safety"),
                  asyncio.create_task(s.orchestrator.run(), name="orchestrator")]
        if server is not None:
            tasks.append(asyncio.create_task(server.serve(), name="hud"))
        try:
            done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                if task.exception():
                    raise task.exception()
        finally:
            s.orchestrator.stop_loop()
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)


cli = cyclopts.App(help="Run BenchMate: arm, planner, memory streams and HUD in one process.")


@cli.default
def main(
    mode: str | None = None,
    planner: str | None = None,
    port: int | None = None,
    no_hud: bool = False,
    failure_rate: float = 0.0,
    delay: float = 1.0,
    seed: int | None = None,
    console: bool = False,
    verbose: bool = False,
) -> None:
    """
    Parameters
    ----------
    mode: mock | sim | real (default: settings.yaml)
    planner: fake (rules, no model) | gemini | hybrid (Gemini only for detection) (default: settings.yaml)
    port: HUD port (default: settings.yaml)
    no_hud: run without the HTTP server
    failure_rate: mock only: chance that a skill fails
    delay: mock only: seconds each skill takes
    seed: mock only: random seed
    console: print what happens and take typed commands in this terminal (/help for the list)
    verbose: console: also print info logs from the skills and the orchestrator
    """
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
    settings = load_settings()
    mode = mode or settings.get("mode", "mock")
    planner = planner or settings.get("planner", "fake")
    if mode not in MODES or planner not in PLANNERS:
        sys.exit(f"--mode must be one of {MODES} and --planner one of {PLANNERS}")
    if planner != "fake" and not (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")):
        sys.exit("GEMINI_API_KEY is not set: add it to benchmate/.env, or use --planner fake")
    os.chdir(ROOT)
    try:
        asyncio.run(amain(mode, planner, port=port, no_hud=no_hud, failure_rate=failure_rate, delay=delay, seed=seed,
                          console=console, verbose=verbose))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    cli()
