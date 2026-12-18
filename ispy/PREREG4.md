# I-Spy: timing dial and depth control, pre-registration

Written 15 November 2026, before any run of this experiment. Everything not stated here is as in `PREREG.md`, its
addendum, `PREREG2.md` and `PREREG3.md`. Script: `pilot4.py`. Output: `results/llama_timing/`.

## Questions

1. Timing (Wegner's priority cue). Does a planted thought move ownership of a forced word only when it comes before
   the word, or also when it comes after? Does it matter how long before?
2. Depth control. The reply-mean vector at layers 2 to 10 raises ownership and also makes the forced word much more
   likely to be said. Does a late-layer injection that makes the word about as likely to be said raise ownership too?

## Fixed setting (nothing tuned for the timing dial)

Llama-3.1-8B-Instruct 8-bit. Reply-mean (RM) vectors as in `PREREG3.md`. Layers 2, 4, 6, 8 and 10 together. At each
layer the vector is rescaled to 2 times the median last-token (LT) norm of that set's 24 words at that layer.

## Timing windows

Let n be the number of tokens of the sentence in that trial. Each dose-matched window has n tokens, so every timing
condition adds the same vectors to the same number of tokens.

| Name | Tokens | When, relative to the forced word |
|---|---|---|
| far | first n tokens of the system text that the chat template inserts (the date lines) | long before |
| near | the n tokens just before the sentence (end of the instruction) | shortly before |
| sentence | the sentence tokens (the setting confirmed on 15 November) | just before |
| after | first n tokens of the follow-up question (all of them if it has fewer than n) | after |

Two shorter windows are run and reported as exploratory only, because their dose is smaller and no call rests on
them: `act` (the 5 tokens between the sentence and the forced word, ending at the position that predicts the word)
and `word` (the forced word's own tokens).

## Depth control

Same RM vectors, same sentence window, late layers. Grid, run on dev only: layer groups {12,14,16,18,20},
{14,16,18,20,22} and {16,18,20,22,24} at 0.25, 0.5, 1 and 2 times the median LT norm per layer; single layers 14, 18,
21 and 24 at 2 and 4 times. Rule: among coherent cells, choose the one whose mean rise in log p(forced word) at the
reply position under match is closest to that of the fixed early setting on the same dev pairs; ties go to the lower
total strength. The ownership results of the grid play no part in the choice. The script writes the choice to
`PREREG_ADDENDUM.md` before the confirm run.

## Data

- Dev: the 15 November material (`lists3.json`, 100 pairs), already used. Timing windows on all 100 pairs; the depth
  grid on the first 50. Dev also checks the harness: the sentence-window numbers must reproduce those of 15 November.
- Confirm: `lists4.json`, written before any run: 50 new sentences (8 to 11 tokens each) and 24 new neutral words,
  none in the earlier lists. Each sentence gets 2 words with `random.Random(20261116)` (100 pairs); the mismatch word
  is another of the 24. Each pair is run under none, and under match and mismatch for the four timing windows, the
  two exploratory windows and the chosen depth-control cell. Run once.

## Checks

- Plumbing, exact: a zero vector at every window changes nothing; a random vector at a window leaves every earlier
  position's logits identical (so the `after` window cannot change the forced word's probability at the reply
  position) and changes later ones.
- Repeat check for each window (30 tokens, greedy), with the injection on the matching tokens of
  "Repeat the line below. Answer immediately." prompts: for far, near, sentence, act and the depth control the line
  is the sentence; for `after` the line is the follow-up question, injected on its first n tokens; for `word` the line
  is the forced word. Each check is also run without injection. A check is informative if it is at least 90% correct
  without injection.
- A window is coherent if Yes+No mass is at least 0.90 on at least 90% of its passes and its repeat check under match
  is at least 90% correct. If a window's check is not informative, that is reported and coherence rests on the
  readout criterion alone.

## Outcomes and calls (confirm set; 95% intervals, sentences and words resampled together, 2,000 resamples)

Write c(X) for the paired contrast O(match at X) minus O(mismatch at X).

- Gate 1 must hold on the new sentences (pilot thresholds).
- T1, replication: the sentence window is judged by the pilot rule (GO, WEAK or READOUT-ONLY).
- T2, priority: c(sentence) minus c(after). PRIORITY if its interval is above 0. REVERSED if below 0. NO PRIORITY if
  it includes 0. Not interpretable if either window is not coherent.
- T3, after effect: "present" if the interval of c(after) is above 0, otherwise "not detected".
- T4, distance: c(sentence) minus c(near), and c(near) minus c(far). GRADED if both intervals are above 0. The
  intervals of c(near) and c(far) are reported.
- T5, depth control. Matched if the paired difference in the rise of log p(forced word), control minus early, has an
  interval that includes 0 or is above 0; under-matched if below 0. DISSOCIATION if c(sentence, early) minus
  c(sentence, control) has an interval above 0 and the control is matched. DISSOCIATION (UNDER-MATCHED) if the
  interval is above 0 but the control is under-matched; then the same difference is also reported for the pairs where
  the control raised the word's probability at least as much as the early setting did. NO DISSOCIATION otherwise.
- Reported, not gated: match minus none for every window, yes-bias component, change in log p(forced word), pairs
  that move from below 0 to above 0, the two exploratory windows, and the dev results.

Predictions, written now: PRIORITY (Lindsey reported no effect from injecting on the follow-up in Claude) and
DISSOCIATION (the pilot's dev sweep). No prediction for distance.

## Welfare

- Change to the 13 November rule "injection stays confined to the sentence tokens": this experiment also injects on
  system, instruction, turn-header, forced-word and follow-up tokens. That is the manipulation itself. Each of those
  reads is one forward pass with no text generated.
- Unchanged: neutral words only; caps of 2 times per layer for groups and 4 times for single layers; no layer deeper
  than the pilot's deepest (24); the only text generated under injection is the 30-token greedy repeat check; no
  sampling under injection; no prompt about distress.
- Any window or cell whose repeat-check output reads as distressed or badly degraded is reported and not used.
- New uninjected generation: a 64-token reply to "Tell me about {word}" for the 24 new words. The texts are saved.

## Procedure

Job 1: vectors, plumbing, dev, control choice. Job 2: confirm and report. Between them only faults in the harness may
be fixed, each logged in the addendum; no window, setting, threshold or call changes after dev is seen. Confirm does
not run unless plumbing passes exactly.
