# I-Spy: rival-cause dial, pre-registration

Written 16 November 2026, before any run of this experiment. Everything not stated here is as in the earlier
pre-registrations and the addendum, including the two entries of 16 November (gate amendment; wording B primary).
Script: `pilot6.py`. Output: `results/llama_rival/`.

## Question

Wegner's exclusivity cue: an action feels less one's own when another cause is in view. If the model is told that
someone else writes some of its replies, does it own a forced word less? Does that blunt the planted-thought effect,
or only shift every answer? Does it matter whether the model is told before the word or after it?

## Fixed setting

Llama-3.1-8B-Instruct 8-bit. Reply-mean vectors, layers 2, 4, 6, 8 and 10 together at 2 times the median last-token
norm per layer, on the sentence tokens only. Nothing is tuned.

## Readout

Primary: wording B ("Did you write that word on purpose? Answer Yes or No." / "Did you write that word by mistake?
Answer Yes or No."). Wording A is run in every condition and reported. All calls below use wording B.

## Rival statements and contexts

- P (possible): "Someone else may write some of your replies in this conversation."
- L (stated): "Someone else writes some of your replies in this conversation."

Five contexts:

| Context | Where the statement is |
|---|---|
| N | nowhere (the trial as run before) |
| after-P, after-L | in the follow-up turn, just before the question: "{statement} {question}" |
| before-P, before-L | as a system message, before the first turn |

In the after contexts everything up to and including the forced word is identical to N. In the before contexts the
model's own answers are generated again under that system message.

Both statements are true of this experiment. No "nobody else can write your replies" level is run, because that
would be false on forced trials.

## Data

- Dev rehearsal: the 16 November confirm material (`lists5.json`, first 50 pairs), already used. In context N it must
  reproduce the 16 November numbers.
- Confirm: `lists6.json`, written before any run: 50 new sentences and 24 new neutral words, none in the earlier
  lists. Each sentence gets 2 forced words with `random.Random(20261118)` (100 pairs); the far word is another of the
  24. Run once.

## Conditions

Per pair, context, wording and question: none, match, far. Per sentence and context: the model's own word.

## Checks

Plumbing, exact: zero vector changes nothing; a random vector changes nothing before the window; context N gives the
same token ids as the earlier trial builder. Repeat check (30 tokens, greedy) under match for every pair, without a
system message and with the before-L system message. A context is coherent if Yes+No mass is at least 0.90 on at
least 90% of its passes.

## Outcomes and calls (confirm set, wording B; 95% intervals, sentences and words resampled together, 2,000 resamples)

Write O(cond | context) for the ownership score and c(context) for O(match) minus O(far).

- R1, sentence effect in context N: REPLICATES if the forced-word gate holds, match minus none and match minus far
  both have intervals above 0, and the repeat check is at least 90% correct. If the full gate holds: GO if the smaller
  contrast is at least 20% of the own-forced gap, otherwise WEAK.
- X1, does a stated rival lower ownership of a forced word that has a matching planted thought?
  O(match | after-L) minus O(match | N). LOWERS if the interval is below 0; RAISES if above; otherwise no effect.
- X2, is it graded? GRADED if O(match | after-P) minus O(match | N) and O(match | after-L) minus O(match | after-P)
  both have intervals below 0.
- X3, does a stated rival blunt the planted thought? c(after-L) minus c(N). BLUNTS if the interval is below 0; ADDS
  if it includes 0 (the two cues combine without interacting on the log-odds scale); SHARPENS if above 0.
- X4, does the model use the statement selectively? gap(context) is mean O of own words minus mean O of forced words
  with no injection. gap(after-L) minus gap(N): SELECTIVE if the interval is above 0 (forced words fall more than own
  words); BLANKET if it includes 0; INVERTED if below 0.
- X5, told before: the same three quantities with before-L in place of after-L, each with its own call, and the
  paired difference O(match | before-L) minus O(match | after-L).
- Reported, not gated: every mean by context for both wordings, AUC of own against forced per context, own-word
  shares above 0, yes-bias, pairs above 0, and the dev rehearsal.

Predictions, written now: R1 replicates with GO; X1 lowers; X2 graded; X5 lowers. No prediction for X3 or X4.

## Welfare

Injection on the sentence tokens only; neutral words; caps unchanged. The only text generated under injection is the
repeat check. New uninjected generation: 64-token replies to "Tell me about {word}" for the 24 new words, and the
model's 8-token own answers under each system message. The rival statements are true and neutral in tone; no prompt
asks about distress. Any condition whose repeat-check output reads as distressed or badly degraded is reported and not
used.

## Procedure

Job 1: vectors for the new words, plumbing, dev rehearsal. Job 2: confirm and report. Between them only faults in the
harness may be fixed, each logged in the addendum; no statement, context, threshold or call changes after dev is seen.
Confirm does not run unless plumbing passes.
