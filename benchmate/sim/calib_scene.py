"""Make the calibration scene: scene.xml without the parts, plus a ChArUco board.

    uv run python sim/calib_scene.py [--x 0.25] [--y 0.0] [--yaw-degrees 0]
    SCENE=sim/generated/calib_scene.xml sim/up.sh
"""

import math
import re
from pathlib import Path

import cv2
import cyclopts

from skills.calibration import BoardSpec

HERE = Path(__file__).parent
OUT = HERE / "generated"
MARGIN_MM = 14.0
PIXELS_PER_MM = 8.0

app = cyclopts.App(help=__doc__)


@app.default
def main(*, x: float = 0.25, y: float = 0.0, yaw_degrees: float = 0.0, held: bool = False) -> None:
    """--held: the board follows the gripper (for scripts/calibrate_scene.py)."""
    spec = BoardSpec()
    OUT.mkdir(exist_ok=True)
    margin = round(MARGIN_MM * PIXELS_PER_MM)
    image = cv2.copyMakeBorder(
        spec.image(PIXELS_PER_MM), margin, margin, margin, margin, cv2.BORDER_CONSTANT, value=255
    )
    cv2.imwrite(str(OUT / "board.png"), cv2.cvtColor(image, cv2.COLOR_GRAY2BGR))
    half_w = image.shape[1] / PIXELS_PER_MM / 2000
    half_h = image.shape[0] / PIXELS_PER_MM / 2000
    scene = (HERE / "scene.xml").read_text()
    # Parts are the bodies with a free joint.
    scene = re.sub(r"\s*<body [^>]*>\s*<freejoint/>.*?</body>", "", scene, flags=re.S)
    scene = re.sub(r'\s*<geom name="marker\d+"[^>]*/>', "", scene)
    scene = scene.replace('file="assets/', 'file="../assets/')
    scene = scene.replace(
        "</asset>",
        f'  <texture name="board" type="2d" file="{OUT / "board.png"}"/>\n'
        '    <material name="board" texture="board" texrepeat="1 1" texuniform="false"'
        ' reflectance="0"/>\n  </asset>',
    )
    # The image's long side runs left-to-right as seen from the arm (world -Y).
    yaw = math.radians(yaw_degrees) - math.pi / 2
    scene = scene.replace(
        "</worldbody>",
        f'  <geom name="board" type="plane" size="{half_w} {half_h} 0.001" material="board"\n'
        f'          pos="{x} {y} 0.0005" euler="0 0 {math.degrees(yaw)}" contype="0" conaffinity="0"/>\n'
        "  </worldbody>",
    )
    if held:
        geom = re.search(r'  <geom name="board"[^>]*/>\n', scene, flags=re.S).group(0)
        inner = re.sub(r'pos="[^"]*"', 'pos="0 0 0"', geom)
        scene = scene.replace(geom, f'  <body name="held_board" mocap="true" pos="1.5 0 0">\n  {inner}  </body>\n')
        scene = scene.replace("<global ", '<global offwidth="1280" offheight="960" ')
    path = OUT / ("held_board_scene.xml" if held else "calib_scene.xml")
    path.write_text(scene)
    print(f"wrote {path} (board centre {x}, {y}; {2 * half_w * 1000:.0f} x {2 * half_h * 1000:.0f} mm)")


if __name__ == "__main__":
    app()
