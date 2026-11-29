"""Finding one target in an image.

A detector is any callable `image (BGR) -> binary mask` of the target. The servo code only
needs that, so the colour detector used for testing can later be replaced by a
Gemini-initialised segmentation without touching the motion code.
"""

from collections.abc import Callable
from dataclasses import dataclass

import cv2
import numpy as np

Detector = Callable[[np.ndarray], np.ndarray]

# OpenCV hue is 0..180.
HUES: dict[str, list[tuple[int, int]]] = {
    "red": [(0, 7), (172, 180)],
    "yellow": [(18, 37)],
    "green": [(45, 76)],
    "cyan": [(80, 99)],
    "blue": [(100, 128)],
    "magenta": [(135, 170)],
}


def colour_detector(colour: str, *, min_saturation: int = 110, min_value: int = 35) -> Detector:
    ranges = HUES[colour]

    def detect(image: np.ndarray) -> np.ndarray:
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        mask = np.zeros(image.shape[:2], np.uint8)
        for low, high in ranges:
            mask |= cv2.inRange(
                hsv, (low, min_saturation, min_value), (high, 255, 255)
            )
        return cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

    return detect


def clutter_detector(*, min_saturation: int = 110, min_value: int = 35) -> Detector:
    """Everything that could block a finger. Here: any strongly coloured pixel.

    Suits colourful parts on a grey mat (the grey gripper is ignored). Black or grey parts
    need a different detector.
    """

    def detect(image: np.ndarray) -> np.ndarray:
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, (0, min_saturation, min_value), (180, 255, 255))
        return cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

    return detect


SUPPORT_FRACTION = 0.35  # a region wrapping this much of the target is what it rests on


def other_things(image: np.ndarray, target: np.ndarray, clutter: Detector) -> np.ndarray:
    """Mask of things that are not the target and not what the target is resting on."""
    grown = cv2.dilate(target, np.ones((7, 7), np.uint8))
    ring = cv2.dilate(target, np.ones((19, 19), np.uint8)) & ~grown
    other = clutter(image) & ~grown
    count, labels = cv2.connectedComponents(other)
    for label in range(1, count):
        region = labels == label
        wraps = np.count_nonzero(region & (ring > 0)) > SUPPORT_FRACTION * np.count_nonzero(ring)
        # Seen from an angle, what a part sits on shows on one side only; but its outline
        # still surrounds the part's centre.
        v, u = np.nonzero(region)
        hull = cv2.convexHull(np.column_stack([u, v]).astype(np.int32))
        ys, xs = np.nonzero(target)
        under = len(xs) and cv2.pointPolygonTest(hull, (float(xs.mean()), float(ys.mean())), False) >= 0
        if wraps or under:
            other[region] = 0
    return other


# Given a wrist frame and the pixel where the part should appear: a detector for that part
# and its blob, or None if nothing is there.
Segmenter = Callable[[np.ndarray, np.ndarray], "tuple[Detector, Blob] | None"]
MAX_POINT_DISTANCE = 160  # pixels from the expected spot, in a 640 wide image


def colour_segmenter(
    image: np.ndarray, pixel: np.ndarray, colours: "tuple[str, ...] | None" = None
) -> "tuple[Detector, Blob] | None":
    """The coloured object nearest the pixel.

    A stand-in for a model-provided box or mask. Black, grey and white parts are not seen.
    """
    best = None
    for colour in colours or HUES:
        base = colour_detector(colour)
        contours, _ = cv2.findContours(base(image), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        for contour in contours:
            if cv2.contourArea(contour) < 150:
                continue
            point = (float(pixel[0]), float(pixel[1]))
            distance = max(0.0, -cv2.pointPolygonTest(contour, point, True))
            if distance <= MAX_POINT_DISTANCE * image.shape[1] / 640 and (best is None or distance < best[0]):
                best = (distance, base, contour)
    if best is None:
        return None
    _, base, contour = best
    mask = np.zeros(image.shape[:2], np.uint8)
    cv2.drawContours(mask, [contour], -1, 255, cv2.FILLED)
    blob = find_blob(image, lambda img: base(img) & mask)
    return None if blob is None else (base, blob)


def skin_detector(image: np.ndarray) -> np.ndarray:
    """Skin-toned, softly saturated pixels (the sim's stand-in hand; a real hand roughly)."""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    # Lit skin is pale (low saturation); shaded skin is darker. Both stay orange-ish.
    mask = cv2.inRange(hsv, (3, 25, 80), (25, 120, 255))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    # Join the lit and shaded parts of one hand into a single filled region.
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(mask)
    for contour in contours:
        cv2.drawContours(filled, [cv2.convexHull(contour)], -1, 255, cv2.FILLED)
    return filled


def colour_at(image: np.ndarray, pixel: tuple[float, float], radius: int = 4) -> str | None:
    """The named colour around a pixel, or None if it is not clearly coloured."""
    u, v = int(round(pixel[0])), int(round(pixel[1]))
    patch = image[max(v - radius, 0) : v + radius + 1, max(u - radius, 0) : u + radius + 1]
    if not patch.size:
        return None
    counts = {c: int(np.count_nonzero(colour_detector(c)(patch))) for c in HUES}
    best = max(counts, key=counts.get)
    return best if counts[best] > 0.3 * patch.shape[0] * patch.shape[1] else None


def only_colour(colour: str) -> "Segmenter":
    """A segmenter that considers one colour: the object of it nearest the expected pixel."""

    def segment(image: np.ndarray, pixel: np.ndarray) -> "tuple[Detector, Blob] | None":
        return colour_segmenter(image, pixel, colours=(colour,))

    return segment


@dataclass(frozen=True)
class Blob:
    centre: np.ndarray  # (u, v) pixels, area centroid
    area: float
    contour: np.ndarray  # N x 2 pixels
    clipped: bool  # touches the image border, so centre and shape are unreliable


def find_blob(image: np.ndarray, detector: Detector, *, min_area: float = 150) -> Blob | None:
    """The largest region the detector reports, or None."""
    mask = detector(image)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    moments = cv2.moments(contour)
    if moments["m00"] < min_area:
        return None
    centre = np.array([moments["m10"], moments["m01"]]) / moments["m00"]
    x, y, w, h = cv2.boundingRect(contour)
    height, width = mask.shape
    clipped = x <= 1 or y <= 1 or x + w >= width - 1 or y + h >= height - 1
    return Blob(centre, moments["m00"], contour[:, 0, :].astype(float), clipped)
