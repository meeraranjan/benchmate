import numpy as np

from skills.point_pick import gemini_point
from skills.scene_map import Bin, SceneMap


def test_gemini_points_are_row_first_on_a_thousand_scale():
    assert gemini_point([500, 250], 640, 480) == (160.0, 240.0)


def test_only_containers_claim_points():
    scene = SceneMap("cam", {}, (Bin("wheels", 0.2, 0.19, 0.024), Bin("handoff", 0.25, -0.17, 0.0)))
    assert scene.bin_containing(0.21, 0.18).name == "wheels"
    assert scene.bin_containing(0.25, -0.17) is None
    assert scene.bin_containing(0.25, 0.0) is None
