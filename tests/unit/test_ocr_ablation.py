from pathlib import Path

import cv2
import pytest

from eval.harness import ocr_ablation as ab
from tests.unit.test_ocr import LINES, needs_tesseract, text_page


def test_levenshtein_counts_insertions_deletions_and_substitutions() -> None:
    assert ab.levenshtein("kitten", "sitting") == 3
    assert ab.levenshtein("", "abc") == 3
    assert ab.levenshtein("abc", "") == 3
    assert ab.levenshtein("same", "same") == 0
    assert ab.levenshtein(["a", "cat"], ["the", "cat"]) == 1  # works on words too


def test_cer_and_wer_ignore_layout_whitespace_but_not_case() -> None:
    assert ab.cer("hello\n  world", "hello world") == 0.0
    assert ab.wer("hello\n  world", "hello world") == 0.0
    assert ab.cer("Hello world", "hello world") == pytest.approx(1 / 11)
    assert ab.wer("the cat sat", "the bat sat") == pytest.approx(1 / 3)
    assert ab.cer("anything", "") == 8.0  # empty reference does not divide by zero


def test_load_set_pairs_photos_with_transcripts(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="no photos"):
        ab.load_set(tmp_path)
    (tmp_path / "README.md").write_text("ignored")
    cv2.imwrite(str(tmp_path / "flat.png"), text_page())
    with pytest.raises(FileNotFoundError, match="no transcript"):
        ab.load_set(tmp_path)
    (tmp_path / "flat.txt").write_text("words")
    [sample] = ab.load_set(tmp_path)
    assert sample.name == "flat" and sample.reference == "words"


def test_every_arm_uses_known_steps_and_the_last_is_the_default() -> None:
    from app.ingestion import ocr

    for steps in ab.ARMS.values():
        assert set(steps) <= set(ocr.STEPS)
    assert list(ab.ARMS.values())[-1] == ocr.DEFAULT_STEPS


@needs_tesseract
def test_main_writes_markdown_and_json(tmp_path: Path) -> None:
    photos = tmp_path / "set"
    photos.mkdir()
    cv2.imwrite(str(photos / "page.png"), text_page())
    (photos / "page.txt").write_text("\n".join(LINES))
    arms = {"raw": (), "default": ab.ARMS["+ adaptive + deskew (default)"]}

    results = ab.run(ab.load_set(photos), arms)
    assert [r.arm for r in results] == ["raw", "default"]
    assert all(r.mean_cer < 0.2 for r in results)  # clean synthetic text reads well

    out = tmp_path / "results"
    ab.main(["--set", str(photos), "--out", str(out)])
    assert "| Arm | Mean CER |" in (out / "ocr-ablation.md").read_text()
    assert (out / "ocr-ablation.json").exists()
