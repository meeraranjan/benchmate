#!/usr/bin/env bash
# Runs once when the devcontainer is created (both GPU and CPU variants).
set -euo pipefail
cd /root/bm_ws

# The workspace is mounted from the host with a different owner.
git config --global --add safe.directory /root/bm_ws
git config --global --add safe.directory /root/bm_ws/rua

# rua is a submodule: fetch it if the repo was cloned without --recurse-submodules.
git submodule update --init --recursive

# RUA from source (station, viewer, examples), as in rua/docs/install-from-source.md.
cd rua
uv sync --locked
uv sync --project examples/mujoco_sim --locked
uv sync --project examples/python --locked
uv run rua-dev setup

# BenchMate (uses the published hebbian-rua wheel that matches the rua checkout).
cd ../benchmate
uv sync --group dev
