# OCR evaluation set

Phone photos of printed pages plus hand-typed transcripts, used by `make eval-ocr`
(`eval/harness/ocr_ablation.py`) to measure what each image clean-up step adds.

## Making the set (~2 h, once)

1. Print about 5 pages from the benchmark papers (`data/papers/`). Pick pages that are
   mostly body text and short (~150–250 words), so typing the transcript is quick.
   Avoid pages that are mostly equations or tables.
2. Photograph each with a phone, covering these conditions:

   | File name | Condition |
   |---|---|
   | `flat.jpg` | flat, even light, phone held straight (the easy baseline) |
   | `tilt_a.jpg`, `tilt_b.jpg` | page rotated about 3–8° in the frame |
   | `shadow_a.jpg`, `shadow_b.jpg` | a shadow or lamp gradient across part of the page |

   Fill the frame with the page. Resize to about 2000 px wide before committing so the
   repo stays small (each file under ~800 KB).
3. Type each page's text into a `.txt` file with the same name (`flat.txt` next to
   `flat.jpg`). Type exactly what is printed, including punctuation and case. Line breaks
   and spacing do not matter (whitespace is collapsed before scoring). Re-join words
   hyphenated across lines. Leave out headers, footers and page numbers only if they are
   cut off in the photo.
4. Run `make eval-ocr`. Results go to `eval/results/ocr-ablation.md`.

## Rules

- Do not retake or drop a photo because it scores badly. That is the point of the set.
- Do not tune clean-up constants on this set and then quote the same set as a result
  without saying so.
- Never generate the photos or the transcripts. A synthetic set would not measure
  real lighting, blur or lens distortion.
