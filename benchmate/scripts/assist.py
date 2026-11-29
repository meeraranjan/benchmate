"""Step-by-step picking for an agent (or a person). Each command prints JSON.

    uv run python scripts/assist.py look                      # images only, nothing moves
    uv run python scripts/assist.py locate 295 793            # scene pixel -> object
    uv run python scripts/assist.py where wrist 640 360 --height-mm 20
    uv run python scripts/assist.py approach 295 793          # go above it and lower partway
    uv run python scripts/assist.py nudge --forward 5 --left -3 --up -10 --turn 10
    uv run python scripts/assist.py grab
    uv run python scripts/assist.py save-bin motors 465 830   # pixel: centre of the bin rim
    uv run python scripts/assist.py place motors              # go above it and drop
    uv run python scripts/assist.py bins

Pixels are full-size pixels of the saved images in data/assist/. scene.jpg is the phone
frame turned 90 degrees counter-clockwise (1280 x 720).
"""

import asyncio
import json

import cyclopts

from skills.api import ROOT
from skills.assist import Assist, load_bins

app = cyclopts.App(help=__doc__)


def run(action) -> None:
    async def go():
        async with Assist.connect() as assist:
            try:
                print(json.dumps(await action(assist)))
            except ValueError as error:
                print(json.dumps({"status": f"failed: {error}"}))

    asyncio.run(go())


@app.command
def look():
    run(lambda a: a.snapshot())


@app.command
def locate(u: float, v: float):
    async def action(a):
        part, colour = await a.locate((u, v))
        return {
            "colour": colour, "position_mm": [round(part.x * 1000), round(part.y * 1000)],
            "height_mm": round(part.top_z * 1000), "width_mm": round(part.width * 1000),
            "length_mm": round(part.length * 1000),
        }

    run(action)


@app.command
def where(camera: str, u: float, v: float, *, height_mm: float = 0.0):
    async def action(a):
        return {"xy_mm": await a.where(camera, (u, v), height_mm / 1000)}

    run(action)


@app.command
def approach(u: float, v: float):
    run(lambda a: a.approach((u, v)))


@app.command
def move(x: float, y: float, z: float, yaw: float, *, opening: float | None = None):
    run(lambda a: a.move(x, y, z, yaw, opening))


@app.command
def nudge(*, forward: float = 0, left: float = 0, up: float = 0, turn: float = 0):
    run(lambda a: a.nudge(forward, left, up, turn))


@app.command
def grab():
    run(lambda a: a.grab())


@app.command(name="save-bin")
def save_bin(name: str, u: float, v: float, *, rim_mm: float = 40):
    run(lambda a: a.save_bin(name, (u, v), rim_mm))


@app.command
def place(name: str, *, offset_forward: float = 0, offset_left: float = 0):
    """offset-*: where the held part's centre hangs relative to the tool, mm."""
    run(lambda a: a.place(name, (offset_forward, offset_left)))


@app.command
def bins():
    print(json.dumps(load_bins(ROOT / "config/bins.json")))


if __name__ == "__main__":
    app()
