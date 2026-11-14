"""OCR clean-up steps, tested on images drawn in the test so no fixtures are needed."""

from pathlib import Path

import cv2
import numpy as np
import pytest

from app.ingestion import ocr

needs_tesseract = pytest.mark.skipif(
    not ocr.tesseract_available(), reason="Tesseract is not installed"
)

LINES = [
    "Retrieval augmented generation",
    "grounds every answer in sources",
    "and refuses when evidence is weak",
    "hybrid search fuses dense and sparse",
    "a reranker orders the candidates",
]


def text_page(lines: list[str] = LINES, width: int = 1800, height: int = 900) -> ocr.Image:
    """White BGR page with black text lines."""
    page = np.full((height, width, 3), 255, dtype=np.uint8)
    for i, line in enumerate(lines):
        cv2.putText(page, line, (60, 120 + i * 150), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (0, 0, 0), 4)
    return page


def test_grayscale_drops_channels_and_keeps_gray_input() -> None:
    page = text_page()
    gray = ocr.to_grayscale(page)
    assert gray.shape == page.shape[:2]
    assert ocr.to_grayscale(gray) is gray
    bgra = np.dstack([page, np.full(page.shape[:2], 255, dtype=np.uint8)])
    assert ocr.to_grayscale(bgra).shape == page.shape[:2]


def test_upscale_only_enlarges_small_images_and_caps_the_factor() -> None:
    big = np.zeros((100, ocr.MIN_WIDTH_PX), dtype=np.uint8)
    assert ocr.upscale_if_small(big) is big
    assert ocr.upscale_if_small(np.zeros((50, 800), dtype=np.uint8)).shape[1] == ocr.MIN_WIDTH_PX
    tiny = ocr.upscale_if_small(np.zeros((10, 100), dtype=np.uint8))
    assert tiny.shape[1] == int(100 * ocr.MAX_UPSCALE)


def test_denoise_removes_isolated_speckles() -> None:
    page = np.full((50, 50), 255, dtype=np.uint8)
    page[10, 10] = page[30, 40] = 0  # single-pixel noise
    assert ocr.denoise(page).min() == 255


@pytest.mark.parametrize("binarize", [ocr.binarize_otsu, ocr.binarize_adaptive])
def test_binarize_outputs_only_black_and_white(binarize: ocr.Step) -> None:
    gray = ocr.to_grayscale(text_page())
    gray = cv2.GaussianBlur(gray, (5, 5), 0)  # introduce in-between grey levels
    assert set(np.unique(binarize(gray))) <= {0, 255}


def test_adaptive_keeps_text_under_a_shadow_that_otsu_loses() -> None:
    """The reason adaptive is the default: a dark gradient across the page."""
    gray = ocr.to_grayscale(text_page()).astype(np.float64)
    shadow = np.linspace(1.0, 0.25, gray.shape[1])  # right side much darker
    shaded = (gray * shadow).astype(np.uint8)

    right = slice(gray.shape[1] * 3 // 4, None)
    paper = gray[:, right] == 255  # where the clean page has no ink
    otsu_paper_ok = (ocr.binarize_otsu(shaded)[:, right][paper] == 255).mean()
    adaptive_paper_ok = (ocr.binarize_adaptive(shaded)[:, right][paper] == 255).mean()
    assert adaptive_paper_ok > 0.95
    assert otsu_paper_ok < adaptive_paper_ok


def test_rotate_pads_with_white() -> None:
    page = np.zeros((100, 200), dtype=np.uint8)
    turned = ocr.rotate(page, 30)
    assert turned[0, 0] == 255
    colour = ocr.rotate(np.zeros((100, 200, 3), dtype=np.uint8), 30)
    assert tuple(colour[0, 0]) == (255, 255, 255)


@pytest.mark.parametrize("tilt", [-7.0, -3.0, 4.0, 8.0])
def test_deskew_recovers_the_tilt_within_one_degree(tilt: float) -> None:
    tilted = ocr.rotate(text_page(), tilt)
    assert ocr.estimate_skew(tilted) == pytest.approx(-tilt, abs=1.0)


def test_deskew_leaves_straight_pages_alone() -> None:
    page = text_page()
    assert ocr.estimate_skew(page) == 0.0
    assert ocr.deskew(page) is page


def test_clean_up_runs_steps_in_order() -> None:
    result = ocr.clean_up(text_page(width=800, height=450))
    assert result.ndim == 2
    assert result.shape[1] == ocr.MIN_WIDTH_PX
    assert set(np.unique(result)) <= {0, 255}
    assert ocr.clean_up(text_page(), steps=()).ndim == 3


def test_load_image_round_trip_and_bad_file(tmp_path: Path) -> None:
    path = tmp_path / "page.png"
    cv2.imwrite(str(path), text_page())
    assert ocr.load_image(str(path)).shape == (900, 1800, 3)
    junk = tmp_path / "junk.png"
    junk.write_bytes(b"not an image")
    with pytest.raises(ValueError, match="could not read image"):
        ocr.load_image(str(junk))


def test_read_text_reports_missing_tesseract(monkeypatch: pytest.MonkeyPatch) -> None:
    def missing(*args: object, **kwargs: object) -> str:
        raise ocr.pytesseract.TesseractNotFoundError()

    monkeypatch.setattr(ocr.pytesseract, "image_to_string", missing)
    with pytest.raises(ocr.OcrUnavailableError, match="brew install tesseract"):
        ocr.read_text(text_page())


@needs_tesseract
def test_read_text_reads_a_tilted_shaded_page() -> None:
    gray = ocr.to_grayscale(ocr.rotate(text_page(), 5)).astype(np.float64)
    shaded = (gray * np.linspace(1.0, 0.5, gray.shape[1])).astype(np.uint8)
    text = ocr.read_text(shaded).lower()
    for word in ("retrieval", "answer", "reranker", "candidates"):
        assert word in text
