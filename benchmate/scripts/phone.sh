#!/usr/bin/env bash
# Check the phone camera connection. No arm needed; runs beside the simulator.
#   scripts/phone.sh            start a camera station and print the phone invite link
#   scripts/phone.sh snapshot   save the latest phone frame to /tmp/bm-phone/overhead.jpg
#   scripts/phone.sh down       stop it
set -euo pipefail
BENCHMATE="$(cd "$(dirname "$0")/.." && pwd)"
RUA="$(dirname "$BENCHMATE")/rua"
DIR=/tmp/bm-phone
HTTP=127.0.0.1:8893   # separate from the simulator's 8792 / 8781
MEDIA=127.0.0.1:8882
cd "$BENCHMATE"

stop() { pkill -f -- "--work-directory $DIR" 2>/dev/null || true; }

case "${1:-up}" in
  down) stop; echo stopped; exit 0 ;;
  snapshot)
    mkdir -p "$DIR"
    curl -sf -m 10 "http://$HTTP/cameras/phone_overhead" -o "$DIR/overhead.jpg" ||
      { echo "no phone frame yet (cameras: $(curl -s -m 5 http://$HTTP/cameras))"; exit 1; }
    # Rotate exactly as the skills do (skills/arm.py CAMERA_ROTATIONS).
    uv run python -c 'import sys, cv2; from skills.arm import decode_frame
p = sys.argv[1]; cv2.imwrite(p, decode_frame("phone_overhead", open(p, "rb").read()))' "$DIR/overhead.jpg"
    echo "saved $DIR/overhead.jpg (rotated as the skills see it)"; exit 0 ;;
esac

if [[ ! -f .env ]] && ! [[ -f "$HOME/.livekit/cli-config.yaml" ]]; then
  echo "No LiveKit credentials: cp .env.example .env and fill it in (or run: lk cloud auth)"; exit 1
fi
stop; sleep 1
mkdir -p "$DIR"
setsid nohup uv run rua serve --no-physics-stand-in --no-recording \
  --profile so101-sim-only-no-real-arm --profile-directory "$RUA/profiles" \
  --work-directory "$DIR" --http-address "$HTTP" --media-address "$MEDIA" \
  >"$DIR/station.log" 2>&1 &

for _ in $(seq 30); do
  if grep -q "^Error" "$DIR/station.log"; then break; fi
  if reply=$(curl -sf -m 5 "http://$HTTP/media/phone-invites" --json '{"label":"overhead"}'); then
    echo "Open this on the phone, allow the camera, then tap Start streaming:"
    echo "$reply" | uv run python -c 'import json,sys; print(json.load(sys.stdin)["url"])'
    echo "Then check a frame with: scripts/phone.sh snapshot"
    exit 0
  fi
  sleep 1
done
echo "Could not create an invite. Station log:"; tail -15 "$DIR/station.log"; stop; exit 1
