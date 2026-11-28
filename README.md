# BenchMate workspace

An SO-101 robot arm as a workbench co-pilot, built on [Hebbian RUA](https://github.com/Hebbian-Robotics/rua).

| Folder | What it is |
|---|---|
| [`benchmate/`](benchmate/README.md) | the project: robot skills, simulator bench, scripts, tests. **Start here.** |
| `rua/` | Hebbian RUA, as a git submodule pinned to the version BenchMate is tested with |
| `.devcontainer/` | development container, in a GPU and a CPU-only variant |
| `benchmate/Hebbian Hackathon Nov 29 2026.pdf` | the project plan |

## Get started

```sh
git clone --recurse-submodules https://github.com/meeraranjan/benchmate.git
# already cloned without it?  git submodule update --init
```

Open the folder in VS Code and choose **Dev Containers: Reopen in Container**, then pick:

- **BenchMate (NVIDIA GPU)**: needs an NVIDIA GPU and the NVIDIA container runtime on the host.
- **BenchMate (CPU only)**: any Linux host with Docker; the simulator renders in software
  (slower camera frames).

Creating the container installs everything (`.devcontainer/post-create.sh`): RUA from the
submodule, its examples, and BenchMate. Then follow [benchmate/README.md](benchmate/README.md).

Both variants pass the host's USB devices through (SO-101 serial port, USB cameras) and keep
Claude Code's settings in a Docker volume, so they survive rebuilds.

To move RUA to a newer version: `cd rua && git fetch && git checkout <tag>`, then commit the
updated `rua` pointer. Keep `hebbian-rua==` in `benchmate/pyproject.toml` at the matching version.
