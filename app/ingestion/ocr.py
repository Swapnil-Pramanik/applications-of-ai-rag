"""OCR for scanned pages and photos: classical image clean-up, then Tesseract.

Tesseract (4+) reads characters with an LSTM network; we only call it. What we
own is the clean-up in front of it. Each step is a small function from image to
image, so each can be tested alone and switched off in the ablation
(`eval/harness/ocr_ablation.py`):

1. grayscale  - colour carries no text information; 3 channels -> 1 (colour spaces)
2. upscale    - Tesseract wants letters ~20-30 px tall (about 300 DPI)
3. denoise    - 3x3 median filter removes speckle without blurring letter edges
4. binarize   - split ink from paper (segmentation). Adaptive thresholding picks a
                threshold per neighbourhood, so a shadow across a phone photo
                does not swallow half the page; Otsu picks one global threshold.
5. deskew     - rotate the page so text lines are horizontal (geometric transform)

Tesseract also binarizes internally (Otsu), so the "no clean-up" baseline is not
completely raw. Clean scans should gain little; photos are where clean-up matters.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import cv2
import numpy as np
import pytesseract
from numpy.typing import NDArray

Image = NDArray[np.uint8]
Step = Callable[[Image], Image]

# Upscale anything narrower than this. A Letter/A4 page at 300 DPI is ~2500 px
# wide; 1600 px keeps body text above ~20 px tall without blowing up memory.
MIN_WIDTH_PX = 1600
MAX_UPSCALE = 3.0

# Adaptive threshold: neighbourhood size (odd, a few letter-heights wide at
# 300 DPI) and how much darker than the local mean a pixel must be to count as ink.
ADAPTIVE_BLOCK_SIZE = 31
ADAPTIVE_C = 15

# Deskew searches this many degrees either way, in steps of DESKEW_STEP. Larger
# tilts are not a phone-photo problem, they are a "hold the phone straight" one.
DESKEW_MAX_ANGLE = 15.0
DESKEW_STEP = 0.5
# The angle search runs on a downscaled copy: 31+ rotations of a 12-megapixel
# photo would take seconds, and the angle does not need full resolution.
DESKEW_SEARCH_WIDTH = 800


class OcrUnavailableError(RuntimeError):
    """Tesseract is not installed, so a page that needs OCR cannot be read."""


def to_grayscale(image: Image) -> Image:
    if image.ndim == 2:
        return image
    code = cv2.COLOR_BGRA2GRAY if image.shape[2] == 4 else cv2.COLOR_BGR2GRAY
    return np.asarray(cv2.cvtColor(image, code), dtype=np.uint8)


def upscale_if_small(image: Image) -> Image:
    width = image.shape[1]
    if width >= MIN_WIDTH_PX:
        return image
    scale = min(MIN_WIDTH_PX / width, MAX_UPSCALE)
    resized = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    return np.asarray(resized, dtype=np.uint8)


def denoise(image: Image) -> Image:
    return np.asarray(cv2.medianBlur(image, 3), dtype=np.uint8)


def binarize_otsu(image: Image) -> Image:
    """One global threshold, chosen to best separate the two brightness peaks."""
    _, binary = cv2.threshold(to_grayscale(image), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return np.asarray(binary, dtype=np.uint8)


def binarize_adaptive(image: Image) -> Image:
    """A threshold per neighbourhood: copes with shadows and uneven lighting."""
    binary = cv2.adaptiveThreshold(
        to_grayscale(image),
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        ADAPTIVE_BLOCK_SIZE,
        ADAPTIVE_C,
    )
    return np.asarray(binary, dtype=np.uint8)


def rotate(image: Image, degrees: float) -> Image:
    """Rotate about the centre (positive = counter-clockwise), padding with white."""
    height, width = image.shape[:2]
    matrix = cv2.getRotationMatrix2D((width / 2, height / 2), degrees, 1.0)
    white: Any = 255 if image.ndim == 2 else (255,) * image.shape[2]
    rotated = cv2.warpAffine(
        image,
        matrix,
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=white,
    )
    return np.asarray(rotated, dtype=np.uint8)


def _line_sharpness(ink: Image) -> float:
    """How strongly ink falls into horizontal rows (the projection profile).

    Sum the ink in each pixel row. When text lines are horizontal, rows alternate
    between full (a line of text) and empty (the gap), so neighbouring row sums
    differ a lot. When the page is tilted, every row cuts through several lines
    and the sums flatten out.
    """
    rows = ink.sum(axis=1, dtype=np.float64)
    return float(np.sum(np.diff(rows) ** 2))


def estimate_skew(image: Image) -> float:
    """The rotation (degrees) that makes text lines most horizontal."""
    gray = to_grayscale(image)
    if gray.shape[1] > DESKEW_SEARCH_WIDTH:
        scale = DESKEW_SEARCH_WIDTH / gray.shape[1]
        gray = np.asarray(
            cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA),
            dtype=np.uint8,
        )
    # Ink as 1, paper as 0, so row sums count ink pixels.
    _, ink = cv2.threshold(gray, 0, 1, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    ink = np.asarray(ink, dtype=np.uint8)

    angles = np.arange(-DESKEW_MAX_ANGLE, DESKEW_MAX_ANGLE + DESKEW_STEP / 2, DESKEW_STEP)
    # rotate() pads with white (255), which on this 0/1 ink image would count as
    # ink along the new corners, so the search pads with 0 (no ink) instead.
    height, width = ink.shape
    centre = (width / 2, height / 2)
    best_angle, best_score = 0.0, -1.0
    for angle in angles:
        matrix = cv2.getRotationMatrix2D(centre, float(angle), 1.0)
        turned = np.asarray(
            cv2.warpAffine(ink, matrix, (width, height), flags=cv2.INTER_NEAREST, borderValue=0),
            dtype=np.uint8,
        )
        score = _line_sharpness(turned)
        if score > best_score:
            best_angle, best_score = float(angle), score
    return best_angle


def deskew(image: Image) -> Image:
    angle = estimate_skew(image)
    return image if angle == 0.0 else rotate(image, angle)


STEPS: dict[str, Step] = {
    "grayscale": to_grayscale,
    "upscale": upscale_if_small,
    "denoise": denoise,
    "binarize_otsu": binarize_otsu,
    "binarize_adaptive": binarize_adaptive,
    "deskew": deskew,
}

# What uploads use. Adaptive is the provisional binarizer: the OCR ablation
# decides between it and Otsu (eval/results/ocr-ablation.md).
DEFAULT_STEPS: tuple[str, ...] = ("grayscale", "upscale", "denoise", "binarize_adaptive", "deskew")


def clean_up(image: Image, steps: Sequence[str] = DEFAULT_STEPS) -> Image:
    for name in steps:
        image = STEPS[name](image)
    return image


def tesseract_available() -> bool:
    try:
        pytesseract.get_tesseract_version()
    except pytesseract.TesseractNotFoundError:
        return False
    return True


def read_text(image: Image, steps: Sequence[str] = DEFAULT_STEPS) -> str:
    """Clean the image up, then let Tesseract read it."""
    cleaned = clean_up(image, steps)
    try:
        return str(pytesseract.image_to_string(cleaned, lang="eng"))
    except pytesseract.TesseractNotFoundError as error:
        raise OcrUnavailableError(
            "this page needs OCR but Tesseract is not installed "
            "(macOS: brew install tesseract; Ubuntu: apt-get install tesseract-ocr)"
        ) from error


def load_image(path: str) -> Image:
    """Read an image file as BGR. OpenCV applies the photo's EXIF rotation."""
    image = cv2.imread(path, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"could not read image {path}")
    return np.asarray(image, dtype=np.uint8)
