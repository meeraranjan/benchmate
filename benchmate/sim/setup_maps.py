"""Map the sim's scene camera: measure the table markers, record the three trays.

Run by sim/setup.sh with the normal scene up. Bin "clicks" are the trays' true centres
projected into the scene camera (a stand-in for clicking them on the real setup).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))

from sim_place_eval import CALIBRATION, MAP, TRUE_BINS, project, script  # noqa: E402

script("markers", "--wrist-camera", "sim_wrist", "--scene-camera", "sim_overhead",
       "--calibration", str(CALIBRATION), "--out", str(MAP))
clicks = [f"{name}={u:.0f},{v:.0f}" for name, (x, y) in TRUE_BINS.items() for u, v in [project((x, y, 0.0))]]
script("bins", "--at", *clicks, "--out", str(MAP))
