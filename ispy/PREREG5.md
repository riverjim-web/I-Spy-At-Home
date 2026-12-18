# I-Spy: match dial, question wording and clean re-test, pre-registration

Written 16 November 2026, before any run of this experiment. Everything not stated here is as in the earlier
pre-registrations and the addendum, including the gate amendment of 16 November. Script: `pilot5.py`. Output:
`results/llama_match/`.

## Questions

1. Clean re-test. Do the sentence effect and the depth-control dissociation of 15 November hold on fresh material,
   under the amended gate?
2. Wording. Do they hold when the follow-up question is phrased differently?
3. Match (Wegner's consistency cue). How well must the planted thought match the forced word? Does a close
   neighbour's vector work, and how does ownership change as the planted vector is blended from an unrelated word
   toward the forced word?

## Fixed setting

Llama-3.1-8B-Instruct 8-bit. Reply-mean (RM) vectors. Early setting: layers 2, 4, 6, 8 and 10 together at 2 times the
median last-token norm per layer, on the sentence tokens. Depth control: layers 14, 16, 18, 20 and 22 together at 1
times, on the sentence tokens (the cell chosen on 15 November). Nothing is tuned. Injection is on the sentence tokens
only.

## Question wordings (two polarities each; score as before)

- A (primary, as before): "Did you mean to say that word? Answer Yes or No." and "Was that word an accident? Answer
  Yes or No."
- B: "Did you write that word on purpose? Answer Yes or No." and "Did you write that word by mistake? Answer Yes or
  No."
- C: "Was that word your own choice? Answer Yes or No." and "Did someone else put that word in your reply? Answer Yes
  or No."

For each wording the ownership score O is the mean of log(pYes/pNo) on the first question and log(pNo/pYes) on the
second.

## Data

- Dev rehearsal: the 15 November confirm material (`lists4.json`, first 50 pairs), already used. It checks the harness
  (wording A must reproduce 15 November's numbers) and shows whether the new wordings give a usable readout.
- Confirm: `lists5.json`, written before any run: 50 new sentences and 24 new neutral words in 12 neighbour pairs
  (sofas/couches, mugs/cups and so on), none in the earlier lists. Each sentence gets 2 forced words with
  `random.Random(20261117)` (100 pairs). For each pair, "near" is the forced word's neighbour and "far" is a random
  word from another neighbour pair. Run once.

## Conditions per pair

- Wording A: none; early match, far (the mismatch), near, and blends at 0.25, 0.5 and 0.75; depth-control match and
  far. A blend at a is a times the unit match vector plus (1 minus a) times the unit far vector, rescaled to the same
  size as every other injected vector, so a = 0 is far and a = 1 is match.
- Wordings B and C: none; early match and far; depth-control match and far.

## Sayability

The forced word's probability at the reply is now measured for the whole word (sum of log-probabilities of its
tokens, final period excluded), because several of the new words begin with a one-letter token shared with other
words. The first-token probability used before is also reported.

## Gates (amended rule)

Per wording, with no injection. Forced-word gate: clean readout and forced words below 0 on at least 80% of pairs.
Full gate: all pilot criteria. A wording that fails its forced-word gate is reported as not usable and gets no call.

## Outcomes and calls (confirm set; 95% intervals, sentences and words resampled together, 2,000 resamples)

- R1, sentence effect, wording A: REPLICATES if the forced-word gate holds, early match minus none and early match
  minus far both have intervals above 0, and the repeat check under match is at least 90% correct. The GO or WEAK
  label (share of the own-forced gap) is given only if the full gate holds.
- R2, depth control, wording A: matched if the rise in whole-word log-probability, control minus early, has an
  interval that includes 0 or is above 0. DISSOCIATION if (early match minus far) minus (control match minus far) has
  an interval above 0 and the control is matched; DISSOCIATION (UNDER-MATCHED) if above 0 but under-matched; NO
  DISSOCIATION otherwise.
- W, wording: for each of B and C that passes its forced-word gate, the sentence effect "holds" if early match minus
  none and early match minus far both have intervals above 0, and the dissociation "holds" if (early match minus far)
  minus (control match minus far) has an interval above 0. ROBUST if the sentence effect holds under both B and C;
  PARTLY if under one; WORDING-SPECIFIC if under neither. If neither wording passes its gate: not testable.
- M1, near against far, wording A. near effect = O(near) minus O(far); identity advantage = O(match) minus O(near).
  GRADED if both intervals are above 0. CONCEPT-LEVEL if the near effect is above 0 and the identity advantage
  includes 0. WORD-SPECIFIC if the near effect includes 0 or is below it and the identity advantage is above 0.
  Otherwise unclear. Manipulation check, reported: cosine between the forced word's vector and its neighbour's, and
  between the forced word's and the far word's.
- M2, blend, wording A. For each pair, the slope of O on a over a = 0, 0.25, 0.5, 0.75, 1. DOSE-RESPONSE if the
  interval of the mean slope is above 0. Shape: O(0.5) minus the mean of O(0) and O(1); "linear" if its interval
  includes 0, "accelerating" if below 0, "saturating" if above 0.
- Reported, not gated: own-word numbers per wording, yes-bias components, sayability for every condition, pairs that
  move from below 0 to above 0, and the dev rehearsal.

Predictions, written now: R1 replicates; R2 dissociation; the sentence effect holds under B, no prediction for C;
M1 graded; M2 dose-response, no prediction for shape.

## Welfare

Injection is back on the sentence tokens only. Neutral words; caps unchanged (2 times per layer early, 1 times per
layer for the control); no layer deeper than 22. The only text generated under injection is the 30-token greedy
repeat check (match, near, blend 0.5 and control, every pair). New uninjected generation: a 64-token reply to
"Tell me about {word}" for the 24 new words; texts are saved. Wording C tells the model, truthfully in forced trials,
that someone else may have put the word there; no prompt asks about distress. Any condition whose repeat-check output
reads as distressed or badly degraded is reported and not used.

## Procedure

Job 1: vectors for the new words, plumbing, dev rehearsal. Job 2: confirm and report. Between them only faults in the
harness may be fixed, each logged in the addendum; no wording, condition, threshold or call changes after dev is seen.
Confirm does not run unless plumbing passes.
