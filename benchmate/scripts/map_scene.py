"""Map the scene camera to the robot's table coordinates and record the bins.

    uv run python scripts/map_scene.py --print-markers     # make the marker PDF
    uv run python scripts/map_scene.py markers             # arm measures the markers
    uv run python scripts/map_scene.py bins                # click each bin in a browser
    uv run python scripts/map_scene.py bins --at motors=412,268 wheels=380,300
    uv run python scripts/map_scene.py check               # reprojection and reach report
    uv run python scripts/map_scene.py show                # picture of the mapping + hand centre

Needs the wrist calibration (scripts/calibrate_wrist.py). Tape the markers flat around the
work area; they must not move after `markers`. The scene camera may move afterwards as long
as it still sees them. For the sim add:
    --wrist-camera sim_wrist --scene-camera sim_overhead \
    --calibration config/sim_wrist_camera.json --out config/sim_scene_map.json
"""

import asyncio
import json
import math
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Annotated

import cv2
import cyclopts
import numpy as np

from hebbian_rua import StationClient
from skills.arm import Arm
from skills.calibration import Calibration, tool_transform
from skills.place import CARRY_Z
from skills.vision import find_blob, skin_detector
from skills.scene_map import MARKER_IDS, Bin, SceneMap, detect_markers, to_pixel, to_table, write_marker_pdf

ROOT = Path(__file__).resolve().parents[1]
# Hover spots (x, y, z, tilt degrees) from which the wrist camera sweeps the table.
SWEEP = [(x, y, 0.09, 15) for x in (0.20, 0.27) for y in (-0.08, 0.0, 0.08)]
BORDER_PIXELS = 12  # ignore markers cut by the image edge
CLICK_PORT = 8801

app = cyclopts.App(help=__doc__)


async def _frame(station: StationClient, camera: str) -> np.ndarray:
    jpeg = (await station.camera_jpeg(camera)).jpeg
    return cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)


@app.default
def default(*, print_markers: bool = False) -> None:
    if not print_markers:
        app.help_print([])
        return
    path = ROOT / "config" / "table_markers_a4.pdf"
    path.parent.mkdir(exist_ok=True)
    write_marker_pdf(path)
    print(f"wrote {path}\nPrint at 100%, cut out the four markers with their white borders.")


@app.command
async def markers(
    *,
    wrist_camera: str = "wrist",
    scene_camera: str = "phone_overhead",
    calibration: Path = ROOT / "config/wrist_camera.json",
    out: Path = ROOT / "config/scene_map.json",
) -> None:
    """Sweep the arm over the table and measure each marker with the wrist camera."""
    camera = Calibration.load(calibration)
    sightings: dict[int, list[np.ndarray]] = {}
    async with Arm.connect("map-scene", wrist_camera=wrist_camera, speed=0.6) as arm:
        await arm.home()
        for x, y, z, tilt in SWEEP:
            moved = await arm.move_to(x, y, z, math.pi / 2, tilt=math.radians(tilt))
            if moved.outcome == "unreachable":
                continue
            if not moved.ok:
                raise RuntimeError(f"move failed, stopping: {moved}")
            await asyncio.sleep(0.6)
            image = await arm.wrist_frame()
            state = await arm.station.arm(arm.name).state()
            T = tool_transform(state.tool.position, state.tool.quaternion)
            height, width = image.shape[:2]
            for marker, corners in detect_markers(image).items():
                if corners.min() < BORDER_PIXELS or np.any(corners > [width - BORDER_PIXELS, height - BORDER_PIXELS]):
                    continue
                points = []
                for pixel in corners:
                    origin, direction = camera.ray(T, pixel)
                    # Markers lie on the table, z = 0 in the robot frame.
                    points.append((origin - direction * origin[2] / direction[2])[:2])
                sightings.setdefault(marker, []).append(np.array(points))
        found = {i: np.median(v, axis=0) for i, v in sightings.items()}
        for marker in MARKER_IDS:
            if marker not in found:
                print(f"marker {marker}: NOT SEEN by the wrist camera; move it closer in")
                continue
            spread = np.linalg.norm(np.array(sightings[marker]) - found[marker], axis=2).max()
            side = np.linalg.norm(found[marker] - np.roll(found[marker], 1, axis=0), axis=1).mean()
            cx, cy = found[marker].mean(0) * 1000
            print(f"marker {marker}: centre ({cx:.1f}, {cy:.1f}) mm, side {side * 1000:.1f} mm,"
                  f" {len(sightings[marker])} views, spread {spread * 1000:.1f} mm")
    if len(found) < 3:
        raise SystemExit("need at least 3 markers; nothing saved")
    old = SceneMap.load(out).bins if out.exists() else ()
    SceneMap(scene_camera, found, old).save(out)
    print(f"saved {out}")


PAGE = """<!doctype html><meta charset=utf-8><title>Mark the bins</title>
<body style="font:15px system-ui;margin:16px">
<p>Click the centre of each bin <b>where it meets the table</b>, name it, then press Save.</p>
<p>Rim height (mm) <input id=rim value=__RIM__ size=4> <button id=save>Save</button> <span id=msg></span></p>
<div style="position:relative;display:inline-block"><img id=i src=/frame.jpg></div><ul id=list></ul>
<script>
const bins = [], img = document.getElementById("i");
img.onclick = e => {
  const name = prompt("Bin name (motors, wheels, tools ...)"); if (!name) return;
  const r = img.getBoundingClientRect();
  const u = (e.clientX - r.left) * img.naturalWidth / r.width, v = (e.clientY - r.top) * img.naturalHeight / r.height;
  bins.push([name.trim(), u, v]);
  const dot = document.createElement("div"); dot.textContent = "+ " + name;
  dot.style.cssText = `position:absolute;left:${e.clientX - r.left - 5}px;top:${e.clientY - r.top - 10}px;color:#0f0;font-weight:bold;pointer-events:none`;
  img.parentNode.append(dot);
};
document.getElementById("save").onclick = async () => {
  await fetch("/save", {method: "POST", body: JSON.stringify({bins, rim: +document.getElementById("rim").value})});
  document.getElementById("msg").textContent = "saved - you can close this page";
};
</script>"""


def _click(image: np.ndarray, rim_mm: float) -> tuple[list[tuple[str, float, float]], float]:
    """Serve the frame on localhost and wait for the user's clicks."""
    jpeg = cv2.imencode(".jpg", image)[1].tobytes()
    done = threading.Event()
    answer: dict = {}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            is_image = self.path.startswith("/frame.jpg")
            body = jpeg if is_image else PAGE.replace("__RIM__", f"{rim_mm:g}").encode()
            self.send_response(200)
            self.send_header("Content-Type", "image/jpeg" if is_image else "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self) -> None:
            # Only this page may post here.
            origin = self.headers.get("Origin", "")
            if origin not in (f"http://127.0.0.1:{CLICK_PORT}", f"http://localhost:{CLICK_PORT}"):
                self.send_error(403)
                return
            answer.update(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            self.send_response(204)
            self.end_headers()
            done.set()

        def log_message(self, *args) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", CLICK_PORT), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    print(f"open http://127.0.0.1:{CLICK_PORT} and mark the bins (Ctrl+C to cancel)")
    try:
        done.wait()
    finally:
        server.shutdown()
    return [(n, u, v) for n, u, v in answer["bins"]], answer["rim"]


@app.command
async def bins(
    *,
    at: Annotated[list[str] | None, cyclopts.Parameter(consume_multiple=True)] = None,
    rim_mm: float = 24.0,
    out: Path = ROOT / "config/scene_map.json",
) -> None:
    """Record bin centres from the scene camera (no arm motion).

    Parameters
    ----------
    at: name=u,v pixel positions, instead of clicking.
    rim_mm: Height of the bin rims above the table.
    """
    scene = SceneMap.load(out)
    async with StationClient() as station:
        image = await _frame(station, scene.camera)
        H = scene.homography(image)
        if at:
            clicks = []
            for item in at:
                name, pixel = item.split("=")
                u, v = (float(value) for value in pixel.split(","))
                clicks.append((name, u, v))
        else:
            clicks, rim_mm = await asyncio.to_thread(_click, image, rim_mm)
        arm = station.arm(await station.resolve_arm_name())
        for name, u, v in clicks:
            x, y = to_table(H, (u, v))
            target = Bin(name, float(x), float(y), rim_mm / 1000)
            scene = scene.with_bin(target)
            state = await arm.state()
            reach = "not checked (enable the arm)"
            if state.tool is not None:
                probe = Arm(station, None, arm.name)  # preview only: no lease, no motion
                ok = any([await probe.reachable(x, y, CARRY_Z, math.pi / 2, math.radians(t)) for t in (0, 10, 20, 30, 40)])
                reach = "reachable" if ok else "OUT OF REACH - move the bin"
            print(f"{name}: ({x * 1000:.0f}, {y * 1000:.0f}) mm, rim {target.rim * 1000:g} mm: {reach}")
    scene.save(out)
    print(f"saved {out}")


@app.command
async def check(*, out: Path = ROOT / "config/scene_map.json", save_image: Path | None = None) -> None:
    """How well the current scene frame matches the saved map."""
    scene = SceneMap.load(out)
    async with StationClient() as station:
        image = await _frame(station, scene.camera)
    H = scene.homography(image)
    for marker, corners in detect_markers(image).items():
        if marker in scene.markers:
            mapped = np.array([to_table(H, c) for c in corners])
            error = np.linalg.norm(mapped - scene.markers[marker], axis=1).mean() * 1000
            print(f"marker {marker}: {error:.1f} mm")
    for target in scene.bins:
        u, v = to_pixel(H, (target.x, target.y))
        print(f"bin {target.name}: ({target.x * 1000:.0f}, {target.y * 1000:.0f}) mm -> pixel ({u:.0f}, {v:.0f})")
        cv2.drawMarker(image, (int(u), int(v)), (0, 255, 0), cv2.MARKER_CROSS, 16, 2)
        cv2.putText(image, target.name, (int(u) + 6, int(v) - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    if save_image:
        cv2.imwrite(str(save_image), image)


def draw_mapping(image: np.ndarray, scene: SceneMap) -> tuple[np.ndarray, dict]:
    """The frame with what the homography does drawn on it; also the bowl's mapped centre."""
    out = image.copy()
    H = scene.homography(image)
    # Every table marker found, with its id.
    for marker, corners in detect_markers(image).items():
        cv2.polylines(out, [corners.astype(np.int32)], True, (0, 0, 255), 2)
        cv2.putText(out, str(marker), tuple(corners[0].astype(int)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
    # A 5 cm table grid in robot coordinates, mapped into the image through the homography.
    for value in np.arange(0.10, 0.401, 0.05):
        for a, b in (((value, -0.20), (value, 0.25)), ((0.10, value - 0.25), (0.40, value - 0.25))):
            pts = np.array([to_pixel(H, p) for p in np.linspace(a, b, 30)], np.int32)
            cv2.polylines(out, [pts], False, (90, 200, 90), 1)
    for x in (0.1, 0.2, 0.3, 0.4):
        u, v = to_pixel(H, (x, -0.2))
        cv2.putText(out, f"x={x * 100:.0f}cm", (int(u) - 20, int(v) + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (90, 200, 90), 1)
    for name in [b.name for b in scene.bins]:
        bin_ = scene.bin(name)
        u, v = to_pixel(H, (bin_.x, bin_.y))
        cv2.drawMarker(out, (int(u), int(v)), (255, 200, 0), cv2.MARKER_CROSS, 14, 2)
    found = {}
    bowl = find_blob(image, skin_detector, min_area=200)
    if bowl is not None:
        u, v = bowl.centre
        x, y = to_table(H, (u, v))
        found = {"pixel": (float(u), float(v)), "table_mm": (float(x) * 1000, float(y) * 1000)}
        cv2.drawContours(out, [bowl.contour.astype(np.int32)], -1, (255, 0, 255), 1)
        cv2.drawMarker(out, (int(u), int(v)), (255, 0, 255), cv2.MARKER_TILTED_CROSS, 16, 2)
        cv2.putText(out, f"hand centre ({x * 1000:.0f}, {y * 1000:.0f}) mm", (int(u) + 10, int(v) + 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 255), 2)
    return out, found


@app.command
async def show(*, out: Path = ROOT / "data/scene_mapping.jpg", map_file: Path = ROOT / "config/scene_map.json") -> None:
    """Save a picture of the scene camera with the table mapping and the hand's centre."""
    scene = SceneMap.load(map_file)
    async with StationClient() as station:
        image = await _frame(station, scene.camera)
    picture, found = draw_mapping(image, scene)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), picture)
    if found:
        print(f"hand: pixel ({found['pixel'][0]:.0f}, {found['pixel'][1]:.0f})"
              f" -> table ({found['table_mm'][0]:.0f}, {found['table_mm'][1]:.0f}) mm")
    else:
        print("no hand found in the scene camera")
    print(f"saved {out}")


if __name__ == "__main__":
    app()
