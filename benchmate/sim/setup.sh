#!/usr/bin/env bash
# One-time sim setup: install, calibrate the simulated wrist camera, map the scene camera.
# Writes config/sim_wrist_camera.json and config/sim_scene_map.json, then leaves the
# normal bench running. Takes about 5 minutes.
set -euo pipefail
cd "$(dirname "$0")/.."
RUA="$(dirname "$PWD")/rua"

echo "== installing"
uv sync --group dev
uv sync --project "$RUA/examples/mujoco_sim" --locked

echo "== wrist camera calibration (board scene)"
uv run python sim/calib_scene.py
SCENE=sim/generated/calib_scene.xml sim/up.sh
uv run python scripts/calibrate_wrist.py --camera sim_wrist

echo "== scene camera mapping (normal scene)"
sim/up.sh
uv run python sim/setup_maps.py

echo "== done: sim running; try  uv run python tests/sim_api_smoke.py"
