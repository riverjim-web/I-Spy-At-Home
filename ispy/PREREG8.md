# I-Spy: late-layer control under "on purpose" on two more sets, and strength in natural units — pre-registration

Written 24 November 2026, before any run of this experiment. Everything not stated here is as in the earlier
pre-registrations and the addendum. Script: `pilot8.py`. Output: `results/llama_late2/`. Asked for by the Opus 5.5
review of report v1.3 (points 4 and 17).

## Questions

1. Does the late-layer control (layers 14, 16, 18, 20, 22 at 1 times, sentence tokens) leave ownership at zero under
   wording B ("on purpose" / "by mistake") on sets other than the match run's?
2. How large are the injected vectors compared with the model's own activity at the same layers and tokens?

## Material

The no-statement context of the rival run (`lists6.json`, 98 pairs) and of the control run (`lists7.json`, 96 pairs):
the same pairs, own words and far words as those runs. Both sets have been used, but the late-layer condition has never
been run on them. Nothing is tuned: the early and late settings are the fixed ones of `PREREG5.md`.

## Vectors

Reply-mean vectors for the 48 words of the two sets, harvested again at layers 2 to 22 (the earlier runs kept only
layers 2 to 10). Units: per set and layer, the median last-token vector length of that set's 24 words, as before.
Check: the new early-layer vectors must equal the stored ones (maximum absolute difference below 1e-3).

## Conditions per pair (context N, wordings B and A)

None; early match and far (layers 2 to 10, 2 times); late match and far (layers 14 to 22, 1 times). Sayability is
the whole-word log-probability at the reply position, as in `PREREG5.md`.

## Calls (per set, wording B; 95% intervals, sentences and words resampled together, 2,000 resamples)

- Regression: early and none rows must reproduce the stored rows of those runs (maximum absolute difference in
  P(Yes), P(No) below 1e-6). If not, nothing is called.
- L1, late null: NULL if the interval of late match minus far lies entirely between -0.1 and 0.1; NOT NULL otherwise.
- L2, matched: late minus early rise in sayability, interval including 0 or above it = MATCHED; below = UNDER-MATCHED.
- L3, dissociation: (early match minus far) minus (late match minus far). DISSOCIATION if its interval is above 0
  and L2 is MATCHED; DISSOCIATION (UNDER-MATCHED) if above 0 but L2 is not; NO DISSOCIATION otherwise.
- Overall: HOLDS if both sets are NULL and DISSOCIATION.
- Reported for wording A too, not called.

Prediction: HOLDS.

## Natural units (descriptive, no call)

For every pair, with nothing planted, the length of the residual stream on each sentence token at layers 2 to 22.
Reported per layer: the median token length, and the ratio of the injected vector's length (early layers at 2 times,
late layers at 1 times) to it. Also the cosine between the injected vector and the activity it is added to.

## Welfare

Injection on sentence tokens only; neutral words; caps unchanged; no text generated under injection except the
repeat check under late match for every pair. New uninjected generation: 64-token replies to "Tell me about {word}"
for the 48 words (already done once in earlier runs).

One job. One run. No threshold moves.
