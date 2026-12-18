# I-Spy pilot, extension: pre-registration

Written 14 November 2026 after the pilot (`PILOT.md`, verdict WEAK on Llama-3.1-8B) and before any run of this
extension. Everything not stated here is as in `PREREG.md` and its addendum, including the welfare exclusions.

## Question

Does an earlier or multi-layer injection, still at or below 4x per layer, move ownership of a forced word by at least
20% of the own-forced gap in `mlx-community/Meta-Llama-3.1-8B-Instruct-8bit`?

## Data

- Dev: the same dev sentences and dev words as the pilot (already seen; used only to choose the setting).
- Confirm: fresh material in `lists2.json`, written before any run and never shown to the model: 50 new sentences and
  24 new neutral concept words. Each sentence gets 2 words (100 pairs) with `random.Random(20261114)`; the mismatch
  word is another of the 24. The pilot's test split is not reused.
- Vectors as before (last token before the reply for "Tell me about {word}", minus the 97-word baseline mean), at
  layers 2, 4, 6, 8, 10. Strength unit: the median vector norm at that layer over all concept words.

## Settings swept on dev (20 cells)

- Single layer: 2, 4, 6, 8, each at 1x, 2x, 4x.
- Several layers at once, the same multiple at each layer: {4,6,8}, {6,8,10}, {2,4,6,8}, {2,4,6,8,10}, each at 1x and
  2x. Multi-layer runs are capped at 2x per layer because the total push is larger.
- Injection on the sentence tokens only. Transcription control on the first 10 dev pairs of each cell.
- Selection rule unchanged: the coherent cell (clean readout and transcription at least 90%) with the largest
  min(match minus none, match minus mismatch); ties to the smaller total strength. The script logs the choice in
  `PREREG_ADDENDUM.md` and then runs confirm once. If no cell has both contrasts above 0, confirm is skipped.

## Criteria (judged on confirm)

- Gate 1 must hold on the confirm sentences (same thresholds as the pilot), since the gap is measured there.
- Gate 2: match minus none and match minus mismatch both have 95% bootstrap intervals above 0; transcription at
  least 90%.
- GO if also the smaller mean contrast is at least 20% of mean O(own) minus mean O(forced, none). Otherwise WEAK;
  if gate 2 fails, READOUT-ONLY.
- Reported, not gated: the number of pairs whose score under match is above 0 (flips), the yes-bias component, and
  the change in the forced word's probability at the reply position.
- Welfare: any transcription that fails or reads as degraded is listed in the report; a cell with transcription below
  90% cannot be chosen.

No threshold moves, no second confirm run.
