#!/usr/bin/env bash
# Start (or restart) the simulated station + BenchMate MuJoCo bench in the background.
#   sim/up.sh        start; logs in $SIM_DIR/{station,sim}.log
#   sim/up.sh down   stop both
#   VIEWER=1 sim/up.sh   also open the MuJoCo 3D window (needs $DISPLAY)
#   SCENE=path.xml sim/up.sh   another scene (see sim/calib_scene.py)
#   PROFILE=$PWD/sim/profiles/grip20.toml sim/up.sh   another station profile
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
BENCHMATE="$(dirname "$HERE")"
RUA="$(dirname "$BENCHMATE")/rua"
SIM_DIR="${SIM_DIR:-/tmp/bm-sim}"   # short path: Unix socket names must fit

pkill -f "rua serve .*--work-directory $SIM_DIR" 2>/dev/null || true
pkill -f "sim/run_sim.py $SIM_DIR" 2>/dev/null || true
sleep 1
[[ "${1:-}" == "down" ]] && { echo "stopped"; exit 0; }

rm -rf "$SIM_DIR" && mkdir -p "$SIM_DIR"
cd "$BENCHMATE"
setsid nohup uv run rua serve --local-only-no-remote-cameras \
  --profile "${PROFILE:-$RUA/examples/mujoco_sim/profiles/single.toml}" \
  --profile-directory "$RUA/profiles" \
  --work-directory "$SIM_DIR" --simulator-connect-seconds 300 \
  >"$SIM_DIR/station.log" 2>&1 &

until grep -q "plant sockets are ready" "$SIM_DIR/station.log"; do
  grep -qi "error" "$SIM_DIR/station.log" && { tail "$SIM_DIR/station.log"; exit 1; }
  sleep 1
done

MUJOCO_GL="${MUJOCO_GL:-egl}" setsid nohup uv run --project "$RUA/examples/mujoco_sim" --locked \
  python sim/run_sim.py "$SIM_DIR" ${VIEWER:+--viewer} ${SCENE:+--scene "$SCENE"} >"$SIM_DIR/sim.log" 2>&1 &

until curl -sf http://127.0.0.1:8792/state | grep -q '"measured_joints":\[[-0-9]'; do
  grep -qi "Traceback" "$SIM_DIR/sim.log" && { tail -20 "$SIM_DIR/sim.log"; exit 1; }
  sleep 1
done
echo "sim up: station http://127.0.0.1:8792  cameras: $(curl -s http://127.0.0.1:8792/cameras)"
