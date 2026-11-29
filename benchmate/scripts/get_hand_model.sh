#!/usr/bin/env bash
# Download the MediaPipe hand model (and a sample photo for the test) into models/.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p models
base=https://storage.googleapis.com
curl -sSfL -o models/hand_landmarker.task \
  "$base/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
curl -sSfL -o models/sample_hands.jpg "$base/mediapipe-tasks/hand_landmarker/woman_hands.jpg"
ls -la models
