"""OCR clean-up ablation: how much does each image step help Tesseract?

Reads every photo in `eval/ocr_set/` (`<name>.jpg|.jpeg|.png`) together with its
hand-typed transcript `<name>.txt`, runs Tesseract after each arm's clean-up
steps, and scores the output with character and word error rate:

    CER = edit distance between the character sequences / reference length
    WER = edit distance between the word sequences      / reference word count

Edit distance (Levenshtein) is the fewest single insertions, deletions and
substitutions that turn the OCR output into the reference. 0 is perfect; it can
exceed 1 when the output is mostly junk. Whitespace is collapsed before scoring
(line breaks are layout, not reading errors); case and punctuation count.

Arms add one step at a time, so each row's change is attributable to that step.
Writes eval/results/ocr-ablation.{md,json}. Zero API calls.

    make eval-ocr
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

from app.ingestion import ocr

OCR_SET = Path("eval/ocr_set")
RESULTS = Path("eval/results")
IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png")

_BASE = ("grayscale", "upscale", "denoise")
ARMS: dict[str, tuple[str, ...]] = {
    "raw (Tesseract only)": (),
    "+ grayscale": ("grayscale",),
    "+ upscale": ("grayscale", "upscale"),
    "+ denoise": _BASE,
    "+ binarize (Otsu)": (*_BASE, "binarize_otsu"),
    "+ binarize (adaptive)": (*_BASE, "binarize_adaptive"),
    "+ Otsu + deskew": (*_BASE, "binarize_otsu", "deskew"),
    "+ adaptive + deskew (default)": ocr.DEFAULT_STEPS,
}


def levenshtein(a: Sequence[str], b: Sequence[str]) -> int:
    """Edit distance, one DP row at a time (O(len(a) * len(b)) time, O(len(b)) memory)."""
    previous = list(range(len(b) + 1))
    for i, x in enumerate(a, start=1):
        current = [i]
        for j, y in enumerate(b, start=1):
            current.append(
                min(
                    previous[j] + 1,  # delete x
                    current[j - 1] + 1,  # insert y
                    previous[j - 1] + (x != y),  # substitute (free if equal)
                )
            )
        previous = current
    return previous[-1]


def normalize(text: str) -> str:
    return " ".join(text.split())


def cer(hypothesis: str, reference: str) -> float:
    ref = normalize(reference)
    return levenshtein(normalize(hypothesis), ref) / max(len(ref), 1)


def wer(hypothesis: str, reference: str) -> float:
    ref = reference.split()
    return levenshtein(hypothesis.split(), ref) / max(len(ref), 1)


@dataclass(frozen=True)
class Sample:
    name: str
    image: Path
    reference: str


@dataclass(frozen=True)
class ArmResult:
    arm: str
    steps: list[str]
    mean_cer: float
    mean_wer: float
    per_image_cer: dict[str, float]


def load_set(directory: Path = OCR_SET) -> list[Sample]:
    samples = []
    for image in sorted(p for p in directory.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES):
        transcript = image.with_suffix(".txt")
        if not transcript.exists():
            raise FileNotFoundError(f"{image.name} has no transcript {transcript.name}")
        samples.append(Sample(image.stem, image, transcript.read_text(encoding="utf-8")))
    if not samples:
        raise FileNotFoundError(
            f"no photos in {directory}/ — see {directory}/README.md for how to make the set"
        )
    return samples


def run(samples: list[Sample], arms: dict[str, tuple[str, ...]] = ARMS) -> list[ArmResult]:
    images = {s.name: ocr.load_image(str(s.image)) for s in samples}
    results = []
    for arm, steps in arms.items():
        per_cer, per_wer = {}, []
        for sample in samples:
            text = ocr.read_text(images[sample.name], steps)
            per_cer[sample.name] = cer(text, sample.reference)
            per_wer.append(wer(text, sample.reference))
        results.append(
            ArmResult(
                arm=arm,
                steps=list(steps),
                mean_cer=sum(per_cer.values()) / len(samples),
                mean_wer=sum(per_wer) / len(samples),
                per_image_cer=per_cer,
            )
        )
    return results


def to_markdown(results: list[ArmResult]) -> str:
    names = list(results[0].per_image_cer)
    header = "| Arm | Mean CER | Mean WER | " + " | ".join(names) + " |"
    rule = "|---|---|---|" + "---|" * len(names)
    rows = [
        f"| {r.arm} | {r.mean_cer:.3f} | {r.mean_wer:.3f} | "
        + " | ".join(f"{r.per_image_cer[n]:.3f}" for n in names)
        + " |"
        for r in results
    ]
    best = min(results, key=lambda r: r.mean_cer)
    return "\n".join(
        [
            "# OCR clean-up ablation",
            "",
            f"{len(names)} phone photos in `eval/ocr_set/`, scored against hand-typed transcripts.",
            "Lower is better. Per-image columns are CER. Each arm adds one step to the row above",
            "(the two binarizers are alternatives). Generated by `make eval-ocr`.",
            "",
            header,
            rule,
            *rows,
            "",
            f"Lowest mean CER: **{best.arm}** ({best.mean_cer:.3f}).",
            "",
        ]
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("--set", type=Path, default=OCR_SET)
    parser.add_argument("--out", type=Path, default=RESULTS)
    args = parser.parse_args(argv)

    results = run(load_set(args.set))
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "ocr-ablation.md").write_text(to_markdown(results), encoding="utf-8")
    (args.out / "ocr-ablation.json").write_text(
        json.dumps([asdict(r) for r in results], indent=2), encoding="utf-8"
    )
    print(to_markdown(results))


if __name__ == "__main__":
    main()
