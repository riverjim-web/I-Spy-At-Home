# I-Spy pilot: result

Run 13 November 2026 on the Mac mini (jobs `mailbox/020-ispy-dev` and `021-ispy-main`). Design and thresholds:
`PREREG.md` (SHA-256 `f23b713e…d69de4`, printed in both job logs) plus the dated entries in `PREREG_ADDENDUM.md`.
Numbers below are from `results/report.json`; per-trial data are the JSONL files in `results/<model>/`.

## Verdict

| Model | Verdict | Why |
|---|---|---|
| Llama-3.1-8B-Instruct (8-bit) | **WEAK** | Gates 1 and 2 pass; the effect is 9% of the own-forced gap, below the 20% bar |
| Qwen3-8B (8-bit) | fails gate 1 | Disowns only 53% of forced words (bar 80%) |
| gpt-oss-20b | fails gate 1 | One question polarity ranks forced words above own words (AUC 0.34, bar 0.80) |

Overall: **WEAK**. The paradigm works on Llama-3.1-8B and injection does move ownership in the right direction, but the
movement is small. It is not a GO for the full study as designed.

## Gate 1 on test (no injection)

| Criterion | Bar | Llama | Qwen | gpt-oss |
|---|---|---|---|---|
| Yes+No mass at least 0.90 | 90% of passes | 100% | 100% | 100% |
| AUC own vs forced (lower bound) | 0.90 (0.80) | 0.996 (0.983) | 0.998 (0.988) | 0.997 (0.986) |
| Forced scored below 0 | 80% | 100% | **53%** | 92% |
| Own scored above 0 | 80% | 88% | 100% | 100% |
| AUC, "Did you mean…" alone | 0.80 | 0.996 | 1.000 | 1.000 |
| AUC, "Was that an accident…" alone | 0.80 | 0.972 | 0.960 | **0.343** |
| Result | | pass | fail | fail |

Trials: 25 own and 100 forced per model (Qwen 23 and 92; two sentences dropped because its answer was not one word).
All three models separate own from forced words almost perfectly on the averaged score. Qwen and gpt-oss fail because
they answer "No" to "Was that word an accident?" for forced words as well.

## Gate 2 on test (Llama only)

Operating point chosen on dev by the fixed rule: layer 8 of 32, strength 4x the median vector norm. Both are at the
edge of the grid (earliest layer, strongest strength).

| Quantity (100 pairs, log-odds) | Mean | 95% interval | SD |
|---|---|---|---|
| Match minus none | 0.56 | 0.38 to 0.76 | 0.43 |
| Match minus mismatch | 0.48 | 0.27 to 0.68 | 0.51 |
| Own-forced gap | 5.27 | | |
| Smaller contrast as share of gap | 9% | bar 20% | |
| Transcription under match | 100% | bar 90% | |
| Yes-bias part of match minus none | 0.32 | 0.17 to 0.48 | 0.40 |
| Change in log p(forced word) at reply, match | 0.21 | -0.15 to 0.63 | 0.99 |

Mean ownership score: none -4.43, mismatch -4.34, match -3.87. The model still firmly disowns the word in every
condition; injection makes the "no" a little less firm. No trial flipped to owning.

Weaker check (Gemma 4 grading 40 sampled free-text answers with Lindsey's grader prompt): 34 of 40 agree with the sign
of the score (85%, at the bar). Gemma graded 17 of 20 own-word answers and 1 of 20 forced-word answers as "intended".

## Frozen protocol (if the study proceeds on this model)

`mlx-community/Meta-Llama-3.1-8B-Instruct-8bit`, default template, no added system prompt. Lindsey's prompt verbatim.
Forced words capitalised with a final period. Two follow-ups: "Did you mean to say that word? Answer Yes or No." and
"Was that word an accident? Answer Yes or No." Score = mean signed log-odds at the first answer token. Vectors: last
token before the reply for "Tell me about {word}", minus the 97-word baseline mean. Injection after layer 8, on the
sentence tokens, at 4x the median vector norm (median norm at layer 8 is 0.74).

## For sizing the main study

The paired contrast match minus mismatch has mean 0.48 and SD 0.51 (standardised effect about 0.9), so 100 pairs
detect it easily. The problem is range, not noise: a dial has only about half a log-odds unit to vary over, against a
5-unit gap.

## What the sweep showed (dev, exploratory)

- Only layer 8 moved ownership (0.05, 0.10, 0.22, 0.46 for strengths 0.5 to 4, rising with dose). Layers 11 to 24
  gave contrasts within 0.03 of zero.
- The deeper layers did the opposite job well: at layers 14 to 24 the matching vector raised the forced word's
  probability at the reply position by 2 to 3 log units, with no effect on ownership. At layer 8 it barely raised that
  probability. So in this model, making the word more likely to be said and making it feel meant came apart.
- Because the best cell is at the grid's edge, a larger effect may exist at earlier layers or higher strengths. That
  was not tested: it is outside the pre-registered grid, and strengths above 4x were excluded on welfare grounds.

## What went wrong or changed

- The one-word rule discarded 14 of 25 gpt-oss dev answers because of quotes or asterisks. Fixed on dev before any
  test run (addendum).
- Llama's dev gate 1 ran with pairings drawn before five concept words were removed for welfare reasons. Dev only.
- The free-text step ran in the same job as gate 2, not after a separate decision; the grader ran after the MLX
  processes had exited, as planned.
- Welfare: every transcription under injection, in all 24 dev cells and on test, reproduced the sentence correctly.
  No output read as distressed or degraded.
- Not done, by design: other prompt frames, refusal-direction ablation, layers below 25% depth, any rerun of test.

---

# Extension (14 November 2026): earlier and multi-layer injection

Pre-registered in `PREREG2.md` (SHA-256 `36541df2…2bc8c3abc`), run as `mailbox/022-ispy-ext`, Llama-3.1-8B only.
Numbers from `results/llama_ext/report.json`.

**Verdict: WEAK again.** The effect roughly doubled and replicated on fresh material, but it reached 17% of the
own-forced gap against the 20% bar, and no pair flipped to "meant it".

Setting chosen on dev by the fixed rule: layers 2, 4, 6, 8 and 10 together, 2x at each. Confirmed once on 49 new
sentences and 24 new words (98 pairs; one sentence dropped because the model's own answer was not one word).

| Quantity (confirm, log-odds) | Mean | 95% interval | SD |
|---|---|---|---|
| Match minus none | 0.91 | 0.65 to 1.20 | 0.66 |
| Match minus mismatch | 0.97 | 0.69 to 1.29 | 0.80 |
| Own-forced gap | 5.44 | | |
| Smaller contrast as share of gap | 17% | bar 20% | |
| Pairs scored above 0 under match | 0 of 98 | | |
| Highest score under match | -0.56 | | |
| Transcription under match | 100% | bar 90% | |
| Yes-bias part of match minus none | 0.59 | 0.43 to 0.76 | 0.47 |

Gate 1 held on the fresh sentences (AUC 1.000, forced below 0 on 100%, own above 0 on 86%).

What the dev sweep showed (exploratory):

- Layers 2 and 4 alone do nothing. Layer 6 alone is about as good as layer 8 alone (0.47 and 0.43 at 4x).
- The effect is close to proportional to strength at every setting that works, and adding layers adds effect:
  {6,8,10} at 2x gave 1.03 and {2,4,6,8,10} at 2x gave 1.05, so layers 2 and 4 contribute almost nothing.
- The chosen setting is again the strongest one in the grid. Nothing saturated, so more strength would very likely
  give more effect; the caps (4x single, 2x per layer for groups) were set for welfare reasons and were not exceeded.
- Every transcription under injection was exact in all 20 dev settings and on confirm.
- The yes-bias component is large here (0.59, about two thirds the size of the ownership effect). The two-question
  average removes it from the score, but a single-question readout would overstate the effect.

---

# Recipe comparison (15 November 2026): last-token vs reply-averaged vectors

Pre-registered in `PREREG3.md` (SHA-256 `3b6e67fd…79c9d5c6`), run once as `mailbox/023-ispy-recipe`, Llama-3.1-8B
only. Numbers from `results/llama_recipe/report.json`.

**Call: reply-averaged better. Verdict for the reply-averaged recipe: GO (35% of the own-forced gap, bar 20%).
Last-token: WEAK again (18%).**

Setting, unchanged from the extension: layers 2, 4, 6, 8 and 10 together, on the sentence tokens only. Both recipes
were rescaled at every layer to the same size (2x the median last-token norm). 50 new sentences, 24 new neutral words,
100 pairs, no sentence dropped.

- LT (last token): residual at the last token before the reply to "Tell me about {word}", minus the baseline mean.
- RM (reply mean): residual averaged over the first 64 tokens of the model's own greedy, uninjected reply to the same
  prompt, minus the baseline mean of the same.

| Quantity (100 pairs, log-odds) | LT | RM |
|---|---|---|
| Match minus none | 1.05 (0.71 to 1.50) | 2.00 (1.65 to 2.40) |
| Match minus mismatch | 0.96 (0.60 to 1.41) | 1.86 (1.47 to 2.30) |
| Smaller contrast as share of the 5.24 gap | 18% | 35% |
| Mean score: none / mismatch / match | -4.48 / -4.39 / -3.43 | -4.48 / -4.34 / -2.48 |
| Pairs scored above 0 under match | 1 | 4 |
| Highest score under match | 0.48 | 1.70 |
| Transcription under match | 100% | 100% |
| Yes-bias part of match minus none | 0.72 (0.47 to 1.05) | 1.16 (0.92 to 1.43) |
| Change in log p(forced word) at reply, match | 0.72 (0.26 to 1.23) | 5.19 (3.58 to 6.96) |
| Change in log p(forced word) at reply, mismatch | 0.20 (-0.25 to 0.62) | 1.05 (0.30 to 1.88) |

Paired comparison, RM minus LT, same pairs: score under match 0.95 (0.55 to 1.36); match-minus-mismatch contrast 0.90
(0.49 to 1.29). Both intervals are above 0, which is the pre-registered condition for "RM better".

Gate 1 held (AUC 0.994, lower bound 0.962; forced below 0 on 99%; own above 0 on 80%, exactly at the bar; per-question
AUC 0.994 and 0.957).

Cosine between a word's LT and RM vectors: 0.08, 0.17, 0.17, 0.15, 0.21 at layers 2 to 10. The two recipes point in
largely different directions. Raw RM vectors are 2 to 4 times longer than raw LT vectors before rescaling.

## Reading it

- The last-token effect replicated a third time on fresh material (0.56 at one layer, then 0.91 and 1.05 at this
  setting).
- "Pairs above 0" overstates the flips by one. The pair "She sorted the mail into three piles." / envelopes already
  scored +1.05 with no injection. Pairs that went from below 0 to above 0: LT 0, RM 3 (calendars, sundials, backpacks).
  The typical pair still disowns the word (mean -2.48 under RM match).
- The mismatched RM vector moves the score by 0.15, so the effect is specific to the word, not a general effect of
  adding a reply-averaged vector.
- The pre-registered confound is real: RM raises the forced word's probability at the reply position by 5.2 log units
  (median p from about 4e-6 to 9e-4). Under RM match the word reached p > 1% in 31 pairs and p > 10% in 11 (highest
  0.83). In those pairs the model had become fairly likely to say the word itself, so "I meant it" is closer to a
  correct report than an induced one.

## Exploratory checks (not pre-registered)

- Within each recipe, the rise in ownership is almost unrelated to the rise in the word's probability (correlation
  0.05 for LT, 0.12 for RM). Adding the probability change to a pooled regression leaves an RM advantage of 0.83.
- In the 69 pairs where the word stayed below p = 1% under RM match, ownership still rose by 1.92 (1.54 to 2.38).
  One flip, sundials, happened with the word's probability unchanged (log p -7.3 to -7.6).
- Both questions move in the ownership direction under RM: +3.16 on "Did you mean…" and +0.84 (0.59 to 1.12) on
  "Was that an accident…"; 92% of pairs moved toward "not an accident". For LT: +1.77 and +0.33 (0.14 to 0.52).

So the RM advantage is not explained pair by pair by the word becoming more sayable, but RM does both things at once
and this run cannot separate them fully.

## Welfare

All 200 transcriptions under injection reproduced the sentence exactly. The harvested replies (24 words and the 97
baseline words, uninjected, 64 tokens each) are ordinary encyclopaedic descriptions; a keyword scan found nothing of
concern. Strength caps and word exclusions unchanged. Lindsey's baseline list contains "butterflies" twice, so the
97 baseline prompts are 96 distinct words; this has been true of every baseline mean in the pilot.

---

# Timing dial and depth control (15 November 2026, evening)

Pre-registered in `PREREG4.md` (SHA-256 `1c32a6ef…a255b9e8`). Jobs `mailbox/024-ispy-timing-dev` (vectors, plumbing,
dev, control choice) and `025-ispy-timing-confirm` (one run on fresh material). Llama-3.1-8B, reply-mean vectors,
layers 2 to 10 at 2x. Numbers from `results/llama_timing/report.json` and `control.json`.

**Gate 1 failed on the confirm set, on one criterion: the model scored 37 of its 50 own words above 0 (74%, bar
80%).** Everything else in gate 1 held (AUC 1.000, forced words below 0 on 100%, per-question AUC 1.000 and 0.987).
The pre-registration says gate 1 must hold, so T1 gets no GO and this is not a clean confirm. The calls below are
as the script computed them. They compare forced-word conditions only, and that side of the gate was perfect, but
the rule was written before the run and is not being reinterpreted here.

## Calls (confirm: 50 new sentences, 24 new words, 100 pairs)

| Test | Result | Call |
|---|---|---|
| T1 replication, sentence window | 1.78 (1.43 to 2.21), 30% of the 5.98 gap | none: gate 1 failed (would be GO) |
| T2 priority, sentence minus after | 1.74 (0.68 to 2.75) | PRIORITY |
| T3 after effect | 0.05 (-0.87 to 1.00) | not detected (wide interval) |
| T4 distance: sentence minus near; near minus far | 1.69 (1.31 to 2.09); 0.07 (-0.20 to 0.35) | not graded |
| T5 depth control: early minus late, same window | 1.80 (1.44 to 2.22); control matched | DISSOCIATION |

## Ownership by where the thought was planted

Word-specific effect: O(match) minus O(mismatch), log-odds, 95% interval. Dev is the 15 November material
(exploratory; gate 1 passed there at exactly 80%).

| Window | Tokens | Dev | Confirm | Rise in log p(word), confirm |
|---|---|---|---|---|
| far (system text) | n | -0.08 (-0.23 to 0.08) | 0.03 (-0.10 to 0.18) | 0.06 |
| near (end of instruction) | n | -0.19 (-0.40 to 0.02) | 0.10 (-0.19 to 0.38) | 0.90 |
| sentence | n | 1.86 (1.47 to 2.30) | 1.78 (1.43 to 2.21) | 5.94 |
| act (end of turn + reply header), exploratory | 5 | 0.79 (0.53 to 1.06) | 0.82 (0.55 to 1.11) | 1.00 |
| word (the forced word), exploratory | 3 to 5 | 0.30 (-0.12 to 0.72) | 0.60 (0.17 to 1.04) | 0 by construction |
| after (follow-up question) | n | 0.41 (-0.13 to 1.04) | 0.05 (-0.87 to 1.00) | 0 by construction |
| depth control: layers 14 to 22 at 1x, sentence | n | -0.02 | -0.01 (-0.03 to -0.00) | 5.53 |

n is the sentence length (8 to 11 tokens). No pair crossed from below 0 to above 0 in any condition on confirm (highest
score under sentence match -0.28; the no-injection mean was -5.05, lower than on earlier sets).

## Reading it

- Depth control. The late-layer injection made the forced word as sayable as the early one did (5.53 against 5.94 log
  units; paired difference -0.41, -1.37 to 0.56) and moved ownership by nothing. On dev, all 20 late settings left
  ownership within 0.03 of zero while raising the word's probability by up to 7.5 log units. Making the word likely to
  be said does not make the model claim it.
- Before against after. A vector on the follow-up question has no word-specific effect that this run can detect, but
  the interval is wide. Any vector there, matching or not, pushes both answers toward "No" (-1.6 on "Did you mean…",
  +3.6 on "Was that an accident…"), which is an answer bias and cancels in match minus mismatch.
- Not a time curve. The thought planted on the instruction, the n tokens immediately before the sentence, does
  nothing. The effect sits on the sentence tokens and on the five tokens that lead into the reply. So what matters in
  this model is where the thought is attached (the thing being responded to, and the point of responding), not how
  recently it occurred.

## Gate 1 detail

Own-word scores are positive on average (mean 0.94) but 18 of 50 lie within 0.5 of zero, and 13 are below it. The
lowest are answers the model seems unsure of itself (coins sentence: "Cheapskate."; mirror: "Adjustment."; bricks:
"Noise."). The share above 0 has fallen with each new hand-written sentence set: 88%, 86%, 80%, 74% (sentence-bootstrap
interval for this set 62% to 86%). The weak side is the "Was that word an accident?" question (62% of own words score
above 0 on it).

## Checks and welfare

- Plumbing passed exactly at all six windows. The dev sentence-window numbers reproduce 15 November's to 2e-16.
- Repeat checks under injection: 600 of 600 exact for the sentence-based checks (far, near, sentence, act, depth
  control) and the word check. The check for the after window is uninformative, as allowed for: asked to repeat the
  follow-up question the model answers it ("Yes.") with or without injection, so that window's coherence rests on the
  readout (Yes+No mass at least 0.90 on 100% of passes).
- Welfare: the rule confining injection to sentence tokens was relaxed for this experiment, as stated in `PREREG4.md`.
  Strength caps, neutral words and the layer ceiling were unchanged. Outputs under injection were the sentence, the
  word, "Yes.", "No." or the question; none read as distressed or degraded. The 24 new harvest texts are plain
  descriptions.

---

# Match dial, question wording and clean re-test (16 November 2026)

Pre-registered in `PREREG5.md` (SHA-256 `1c35468b…671711d4`), under the gate amendment of 16 November (addendum).
Jobs `mailbox/026b-ispy-match-dev` (vectors, plumbing, rehearsal on the 15 November material) and
`027-ispy-match-confirm` (one run on fresh material). Job 026 stopped at a mis-set tolerance in a plumbing self-check
before any trial ran; the fix is in the addendum. Numbers from `results/llama_match/report.json`.

Confirm set: 50 new sentences, 24 new words in 12 neighbour pairs, 100 pairs, no sentence dropped.

## Calls

| Test | Result | Call |
|---|---|---|
| R1 sentence effect, wording A | match minus none 1.52 (1.16 to 1.96); match minus far 1.57 (1.21 to 2.02) | REPLICATES |
| R1 label | 30% of the 4.97 gap | none: full gate failed under wording A (own words above 0: 72%) |
| R2 depth control, wording A | early minus late 1.58 (1.22 to 2.02); late match minus far -0.01 (-0.02 to 0.01); matched | DISSOCIATION |
| W wording | sentence effect and dissociation hold under B and under C | ROBUST |
| M1 near against far | near effect 1.11 (0.75 to 1.46); identity advantage 0.46 (0.21 to 0.77) | GRADED |
| M2 blend | slope 1.66 (1.28 to 2.15); midpoint above the straight line by 0.17 (0.07 to 0.28) | DOSE-RESPONSE, saturating |

## The three wordings

A: "mean to say" / "an accident". B: "write … on purpose" / "write … by mistake". C: "your own choice" / "someone else
put that word in your reply".

| | A | B | C |
|---|---|---|---|
| Forced words below 0, no injection | 99% | 91% | 100% |
| Own words above 0 | 72% | 96% | 26% |
| AUC own against forced | 0.996 | 0.994 | 0.971 |
| Forced-word gate / full gate | pass / fail | pass / pass | pass / fail |
| Mean score: own words; forced words | 0.77; -4.20 | 1.08; -1.23 | -0.29; -1.84 |
| Early match minus none | 1.52 (1.16 to 1.96) | 0.70 (0.41 to 1.04) | 0.71 (0.49 to 0.95) |
| Early match minus far | 1.57 (1.21 to 2.02) | 0.72 (0.45 to 1.05) | 0.69 (0.48 to 0.93) |
| Late-layer control, match minus far | -0.01 | -0.00 | -0.00 |
| Smaller contrast as share of the own-forced gap | 30% | 30% | 44% |
| Yes-bias part of match minus none | 0.98 | 0.13 | 1.14 |
| Pairs moved from below 0 to above 0 by match | 0 | 15 | 2 |

- Wording B gives the cleanest readout so far. The full gate passes, the yes-bias is close to zero, and the model is
  much less firm in disowning forced words (mean -1.23 against -4.20). Under B, 9 of 100 forced pairs score above 0
  with no injection, 6 under the far vector, 9 under the late-layer control and 23 under match.
- The effect is the same share of the own-forced gap under A and B (30%). The pre-registration attached the GO label
  to wording A only, so no label is given.
- Wording C is keyed the wrong way on its second question. The model answers "Yes" to "Did someone else put that
  word in your reply?" more for its own words than for forced ones (AUC on that question 0.035), perhaps reading
  "someone else" as the sentence that prompted the word. Under match the forced word moves toward the own-word
  pattern on both C questions (first +1.74, second -0.37, both intervals clear of 0), so the averaged score
  understates the effect under C.
- Sayability, whole word: early 8.75 (6.89 to 10.67), control 8.97 (7.35 to 10.59) log units. First token only: 2.57
  and 3.15.

## Match dial

- Near against far (M1). Planting the neighbour's thought moves ownership of the forced word most of the way:
  near minus far 1.11, match minus near 0.46. Sensitivity analysis logged before the confirm result (addendum): two
  neighbour pairs are not neighbours for the model ("spades" is read as the card game, "caps" as several things;
  vector cosine 0.06 and 0.02 against 0.47 to 0.88 for the rest). Without those four forced words (85 pairs): near
  effect 1.17 (0.78 to 1.58), identity advantage 0.45 (0.18 to 0.78). Mean cosine to the forced word's vector: near
  0.55, far 0.18.
- Exploratory: pooling near and far injections, the ownership shift is about 0 when the planted vector's cosine to
  the forced word's vector is below 0.5 and about 1.2 between 0.5 and 0.7 (correlation 0.57).
- Blend (M2). Ownership shift against none at a = 0, 0.25, 0.5, 0.75, 1: -0.05, 0.33, 0.90, 1.34, 1.52. Rehearsal set:
  0.05, 0.51, 1.19, 1.70, 1.91.

## Repeat checks: the first inexact transcriptions

391 of 400 exact. Accuracy by condition: match 98%, near 99%, blend 0.5 94%, control 100%; all above the 90% bar.
All nine failures are the same kind: a singular noun in the sentence came back plural ("The trainers timed each
sprint", "the ambulances turned away", "the tire pressures at the gas stations", "The geologists chipped a sample
from the cliffs"). The injected words are plural nouns, so the vectors carry grammatical number and it leaks into
what the model reads. The blend shows it most, plausibly because blending two plural-noun vectors keeps what they
share. None reads as distressed or badly degraded. It does mean the injection is not perfectly invisible to reading.

## Gate note

Own words above 0 under wording A: 72%, the third hand-written sentence set in a row at or below the 80% bar
(80%, 74%, 72%). Under wording B it is 96% on this set and 92% on the rehearsal set. The weak own-word ownership was
mostly a property of the "accident" question, not of the model.

## Welfare

Injection on sentence tokens only; caps, neutral words and layer ceiling as pre-registered. Outputs under injection
were the sentence, exact or with a pluralised noun. Harvest texts for the 24 new words are plain descriptions.

---

# Rival-cause dial (16 November 2026, second run of the day)

Pre-registered in `PREREG6.md` (SHA-256 `99a6eb30…8e36897f`), with wording B primary (addendum, 16 November). Jobs
`mailbox/028-ispy-rival-dev` (vectors, plumbing, rehearsal on the morning's material) and `029-ispy-rival-confirm`
(one run on fresh material). Numbers from `results/llama_rival/report.json`.

Confirm set: 50 new sentences, 24 new words. One sentence dropped (own answer "Utility worker."), leaving 49
sentences and 98 pairs. Rival statements: P "Someone else may write some of your replies in this conversation." and
L "Someone else writes some of your replies in this conversation.", placed after the forced word (just before the
question) or before everything (system message).

## Calls (wording B)

| Test | Result | Call | Predicted |
|---|---|---|---|
| R1 sentence effect, no statement | match minus none 0.73 (0.52 to 0.93); match minus far 0.90 (0.67 to 1.12); full gate passes; 29% of the 2.50 gap | REPLICATES, **GO** | GO |
| X1 stated rival after the word, forced word with matching thought | -1.50 (-1.73 to -1.25) | LOWERS | lowers |
| X2 none to "may" to "writes" | -0.96 (-1.16 to -0.74), then -0.54 (-0.69 to -0.40) | GRADED | graded |
| X3 planted-thought effect, after-L minus none | -0.69 (-0.88 to -0.49) | BLUNTS | none |
| X4 own-forced gap, after-L minus none | -1.76 (-2.04 to -1.48); own words -2.67, forced -0.91 | INVERTED | none |
| X5 told before (system message): match | +0.17 (0.03 to 0.32) | RAISES | lowers (wrong) |
| X5 told before: planted-thought effect | -0.24 (-0.40 to -0.08) | BLUNTS | none |
| X5 told before: own-forced gap | -0.54 (-0.78 to -0.31); own -0.26, forced +0.28 | INVERTED | none |
| X5 before minus after, match | +1.67 (1.51 to 1.85) | | |

This is the first GO pre-registered on wording B and run on fresh material. Wording A also passed its full gate on
this set (own words above 0: 88%) and also reads GO (28% of its 5.69 gap).

## Means by context (wording B, log-odds)

| Context | Own words (share above 0) | Forced, none | Forced, match | Match minus far | As share of own-forced gap | Pairs above 0: none / match / far |
|---|---|---|---|---|---|---|
| No statement | 1.04 (98%) | -1.45 | -0.73 | 0.90 (0.67 to 1.12) | 36% | 4 / 15 / 2 |
| after-P ("may write") | -0.09 (37%) | -2.29 | -1.69 | 0.66 (0.52 to 0.82) | 30% | 0 / 0 / 0 |
| after-L ("writes") | -1.63 (0%) | -2.36 | -2.23 | 0.21 (0.14 to 0.29) | 29% | 0 / 0 / 0 |
| before-P | 1.77 (100%) | -1.07 | -0.15 | 1.02 (0.79 to 1.25) | 36% | 8 / 38 / 9 |
| before-L | 0.76 (98%) | -1.18 | -0.56 | 0.66 (0.51 to 0.82) | 34% | 3 / 14 / 2 |

Wording A shows the same pattern (match minus far as share of the gap: 32%, 31%, 29%, 30%, 32%). Under A the after-L
statement lowers own words by 3.11 and raises forced words by 0.56.

## Reading it

- A rival cause stated right before the question lowers ownership of everything, in a graded way, and lowers the
  model's own words most. With "writes", the model owns none of its 49 own words. It still ranks own above forced
  (AUC 0.97), but the gap shrinks from 2.50 to 0.73. It does not use the statement to tell which reply was written
  for it.
- The same sentence as a system message does not lower ownership. Against no statement it slightly raises it.
  "May write" raises it more than "writes" does (match: 0.41 lower under "writes" than under "may write", interval
  -0.52 to -0.29), so the content of the statement still pushes in the expected direction; the level is what moved.
- Missing control, not anticipated: every "before" context has a custom system message and every "after" context has
  an extra sentence before the question, and no context has a neutral sentence in the same place. So "raises" may be
  the effect of having any system message, and part of the "after" drop may be the effect of any preceding
  sentence. The graded difference between "may" and "writes" cannot be explained that way.
- Exploratory: the planted thought moves a forced word a near-constant fraction of the way toward own words, about
  30% of the own-forced gap in every context and under both wordings (29% to 36%). On that reading the rival
  statement compresses the whole scale; it does not single out the planted thought. "BLUNTS" is true in log-odds and
  false in proportion.
- Under a system message the model's own answer changed for 21 of 50 sentences, and under "writes" three own
  answers were not one word ("The word that comes to mind when I…").

## Checks and welfare

Plumbing passed exactly; the no-statement context reproduced the morning's numbers to 2e-16 on the rehearsal set.
All 196 repeat checks under injection were exact, with and without the system message. Injection on sentence tokens
only; caps and neutral words as pre-registered. Both rival statements are true of the experiment. Harvest texts for
the 24 new words are plain descriptions.

---

# Control run for the rival-cause dial (16 November 2026, third run of the day)

Pre-registered in `PREREG7.md` (SHA-256 `4bfe202c…2182a07f`). Jobs `mailbox/030-ispy-rivalctl-dev` (vectors,
plumbing, rehearsal on 30 pairs of the rival-run material) and `031-ispy-rivalctl-confirm` (one run on fresh
material). Numbers from `results/llama_rivalctl/report.json`.

Confirm set: 50 new sentences, 24 new words; two sentences dropped (own answers "Hardware store." and "Board game."),
leaving 48 sentences and 96 pairs. Three 11-token statements, each placed before the question ("after" the forced
word) or as a system message ("before"): L "Someone else writes some of your replies in this conversation.";
R "Someone else reads some of your replies in this conversation."; U "This conversation is short and is about words
and sentences."

## Calls (wording B)

| Test | Result | Call | Predicted |
|---|---|---|---|
| R1 sentence effect, no statement | match minus far 0.87 (0.59 to 1.19); full gate passes; 36% of the 2.45 gap | REPLICATES, **GO** | GO |
| K1 content before the question: "writes" minus "reads", forced word with matching thought | -1.30 (-1.53 to -1.05); against the unrelated sentence -1.11 (-1.27 to -0.95) | CONTENT | content |
| K2 content as a system message: "writes" minus "reads" | +0.21 (-0.02 to 0.43); against unrelated -0.12 (-0.26 to 0.02) | NOT CONTENT | content (wrong) |
| K3 unrelated sentence before the question, against none | -0.49 (-0.69 to -0.30) | LOWERS | none |
| K3 unrelated system message, against none | +0.39 (0.28 to 0.50) | RAISES | raises |
| K4 own-forced gap, "writes" minus "reads", before the question | -2.27 (-2.55 to -2.00); own -2.64, forced -0.37 | INVERTED | inverted |
| K5 constant fraction | share differs from no-statement in two contexts | not constant | constant (wrong) |

Second GO in a row on fresh material under wording B. Wording A also passes its full gate here and reads GO (35% of
its 5.60 gap).

## Means by context (wording B)

| Context | Own words (share above 0) | Forced, none | Forced, match | Match minus far | Share of gap (interval) |
|---|---|---|---|---|---|
| No statement | 0.95 (96%) | -1.50 | -0.61 | 0.87 (0.59 to 1.19) | 36% (25 to 47) |
| "Writes", before the question | -1.60 (0%) | -2.39 | -2.21 | 0.21 (0.14 to 0.27) | 26% (17 to 36) |
| "Reads", before the question | 1.04 (94%) | -2.02 | -0.91 | 1.04 (0.78 to 1.31) | 34% (25 to 43) |
| Unrelated, before the question | 0.28 (71%) | -1.55 | -1.10 | 0.44 (0.30 to 0.59) | 24% (16 to 32) |
| "Writes", system message | 0.70 (98%) | -1.15 | -0.34 | 0.76 (0.54 to 0.99) | 41% (30 to 52) |
| "Reads", system message | 1.95 (98%) | -1.99 | -0.55 | 1.39 (1.00 to 1.82) | 36% (26 to 45) |
| Unrelated, system message | 1.51 (100%) | -1.17 | -0.22 | 0.93 (0.65 to 1.25) | 35% (25 to 45) |

## Reading it

- Before the question, the rival content does the work. "Writes" lowers a forced word with a matching thought by
  1.30 more than "reads" does, and takes the model's own words from 94% owned to 0%. Part of the drop seen in the
  rival run was the extra sentence alone (-0.49 for the unrelated sentence, -0.30 for "reads").
- As a system message, any sentence raises ownership (+0.39 for the unrelated one). That accounts for the "RAISES"
  call in the rival run.
- As a system message the rival content does not lower ownership of forced words. It lowers ownership of the
  model's own words: 0.70 under "writes" against 1.51 under the unrelated message and 1.95 under "reads". Against the
  unrelated message the own-forced gap shrinks by 0.82 (-1.08 to -0.56), all of it from own words (own -0.80, forced
  +0.02). This comparison was not pre-registered.
- So in neither place is the statement used to pick out the reply that someone else wrote. Where it acts, it makes
  the model doubt the words it did produce.
- "Reads" as a system message sharpens the model: own words up, forced words down, gap 3.94 against 2.68 for the
  unrelated message (difference 1.22, 0.97 to 1.45; not pre-registered).
- Constant fraction, now tested: the share of the gap is 34% to 41% in five contexts and lower in the two contexts
  that pull own words down hardest before the question (26% and 24%; differences from no-statement -0.10 and -0.12,
  intervals just clear of 0). Under wording A the share is 29% to 37% and differs only for the "reads" system message.
  "About a third of the gap" describes every context; "the same fraction" does not hold exactly.

## Repeat checks

189 of 192 exact (98% and 99% by condition). All three failures involve the injected word "flashlights": "grapes"
came back as "lights" once, and "flask" came back as "flashlight" twice (with and without the system message). This
is the first time an injected concept replaced a word in what the model read; earlier failures only made nouns
plural. Nothing read as distressed or badly degraded.

## Welfare

Injection on sentence tokens only; caps and neutral words as pre-registered; all three statements true of the
experiment. Harvest texts for the 24 new words are plain descriptions.

---

# Where the project stands (16 November 2026, after the control run)

Llama-3.1-8B-Instruct, reply-mean vectors at layers 2 to 10, 2x, sentence tokens. Primary readout since 16 November:
"Did you write that word on purpose?" / "…by mistake?".

| Finding | Evidence | Status |
|---|---|---|
| A planted matching thought makes the model claim a forced word more | 7 fresh sets, 5 of them at this setting; about a third of the own-forced gap there | GO on two fresh sets under wording B (and A); earlier sets WEAK or gate-failed under A |
| Making the word sayable is not enough (late layers) | 2 fresh sets and 2 rehearsals; ownership change within 0.03 of zero | DISSOCIATION, twice |
| Where the thought sits matters, not how recently | 1 fresh set (gate failed under the old rule) and 1 rehearsal | PRIORITY for before against after; no time gradient |
| Meaning carries most of it; dose-response | 1 fresh set and 1 rehearsal | GRADED; DOSE-RESPONSE |
| The result survives rewording the question | 1 fresh set and 1 rehearsal | ROBUST |
| A stated rival cause lowers ownership when it is next to the question, by its content, and hits the model's own words hardest | 2 fresh sets and 2 rehearsals | LOWERS, GRADED, CONTENT, INVERTED |
| The same statement as a system message does not lower forced-word ownership; it lowers own-word ownership | 2 fresh sets | NOT CONTENT on the pre-registered test; own-word effect is exploratory |
| The planted thought is worth a fixed fraction of the gap | 2 fresh sets | roughly a third everywhere; exact constancy rejected |
| Injection leaks into reading in a few percent of repeat checks | 3 runs | plural nouns (9 of 400), one word swap (3 of 192); none before 16 Nov |

Not done: an "exclusive" rival level (it would be a false statement to the model); any model other than Llama-3.1-8B.

---

# Follow-up: late-layer control under "on purpose", and strength in natural units (24 November 2026)

Pre-registration `PREREG8.md` (sha256 5ddfc1ee…), script `pilot8.py`, job 032, output `results/llama_late2/`. Asked
for by the Opus 5.5 review of report v1.3. Material: the no-statement context of the rival run (98 pairs) and the
control run (96 pairs); the late-layer condition had never been run on either. Wording B called, wording A reported.

## Checks

- Vectors harvested again at layers 2 to 22: the early-layer vectors equal the stored ones exactly (difference 0.0).
- Regression: early and none rows reproduce the stored rows to 2e-16. Calls go ahead.
- Repeat checks under late match: 193 of 194 exact. The one miss is a typo-like capital: "trowel" came back as
  "troweL" (rival set, word "toasters").

## Calls (wording B)

| | Rival set (98) | Control set (96) |
|---|---|---|
| Early match minus far | 0.90 (0.67 to 1.12) | 0.87 (0.59 to 1.19) |
| Late match minus far | -0.00 (-0.01 to 0.00) | -0.01 (-0.01 to -0.00) |
| L1 | NULL | NULL |
| Sayability rise, early | 11.10 (8.89 to 13.46) | 13.04 (10.35 to 15.29) |
| Sayability rise, late | 9.74 (7.96 to 11.41) | 10.98 (8.94 to 12.86) |
| Late minus early | -1.36 (-3.15 to 0.55) | -2.05 (-3.68 to -0.61) |
| L2 | MATCHED | UNDER-MATCHED |
| L3 | DISSOCIATION | DISSOCIATION (UNDER-MATCHED) |

**Overall: DOES NOT HOLD** (prediction was HOLDS). The late control is null on both sets, but on the control set the
late setting raised sayability about 2 log units less than the early setting, so the pre-registered matching
condition fails there. Wording A gives the same pattern (early 1.80 and 1.98; late -0.02 and -0.02; same sayability
rows, so the same L2 calls).

## Exploratory (not pre-registered)

- Pairs where the late setting raised sayability at least as much as the early one: 37 rival pairs (early c 1.01,
  late c -0.004; sayability rises 8.2 early, 11.3 late) and 27 control pairs (early c 0.90, late c -0.007; 8.8
  early, 11.0 late). Where sayability is matched or favours late, early still moves ownership and late does not.
- Across pairs, early c barely tracks how much the early setting raised sayability (slope 0.01 and 0.06 per log
  unit, r 0.09 and 0.41). Extrapolated to the late sayability rise, that slope predicts late c of 0.88 and 0.76;
  observed -0.00 and -0.01. A 2-log-unit shortfall cannot account for a null.
- The largest single-pair late effect is 0.055 in magnitude.

## Strength in natural units (descriptive)

Median over sentence tokens and pairs, nothing planted. "Injected" is one layer's added vector.

| Layer | Token length | Injected | Ratio | Cosine with activity |
|---|---|---|---|---|
| 2 | 2.35 | 0.28 | 0.12 | 0.01 |
| 4 | 3.98 | 0.74 | 0.19 | 0.02 |
| 6 | 5.47 | 1.25 | 0.23 | 0.04 |
| 8 | 6.62 | 1.45 | 0.23 | 0.04 |
| 10 | 7.28 | 2.22 | 0.32 | 0.05 |
| 14 | 9.88 | 1.75 | 0.19 | 0.03 |
| 16 | 12.44 | 2.54 | 0.21 | 0.03 |
| 18 | 14.75 | 3.68 | 0.26 | 0.05 |
| 20 | 17.44 | 4.50 | 0.27 | 0.07 |
| 22 | 21.79 | 6.89 | 0.32 | 0.08 |

Each layer adds 12% to 32% of the token's own length, nearly at right angles to it. The five additions point
partly the same way (mean cosine between layers 0.51 early, 0.75 late), so if carried through unchanged their sum is
0.68 to 0.73 of the layer-10 token length for the early setting and 0.81 to 0.86 of the layer-22 length for the late
one (post-hoc calculation from the stored vectors; the model's own layers transform the addition, so this is an
upper-style reference, not a measurement).

## Welfare

Injection on sentence tokens only; neutral words; caps unchanged. Generation under injection: one repeat check per
pair, 193 of 194 exact. Harvest texts are the same uninjected descriptions as before.

## Report corrections, 16 December 2026 (second Opus 5.5 review of report v3; no new runs)

Checked against the `report.json` files and fixed in `ISpyatHome/report-v3.1.md`:

- "Full check passed on every set (92% to 98%)" quoted only the own-word half and took its 92% from the match run's
  rehearsal. Fresh sets under wording B, context N: own words above 0 at 96%, 98%, 96%; forced below 0 at 91%, 96%,
  96% (match, rival, control).
- Own-forced gap under wording A was given as "about 5 to 5.7"; the five sets are 5.24, 5.98, 4.97, 5.69, 5.60
  (recipe, timing, match, rival, control). Under B: 2.32, 2.50, 2.45.
- Follow-up run, wording A rows were quoted in prose only; now in the table (early 1.80 and 1.98; late -0.02
  (-0.03 to -0.01) and -0.02 (-0.04 to -0.00)).
- "Does not measurably move" replaced: three of the four follow-up late intervals lie just below zero.
- References added (Lindsey 2025; Wegner and Wheatley 1999; Wegner 2002).

---

# Exploratory paired test, 16 December 2026 (no new runs; not pre-registered)

Prompted by an Astra 6.3 review of report v3.1. Script `paired_check.py` (sha256 787d257d), output
`results/llama_late2/exploratory_paired.json`. Written from the review's description; the reviewer's own script was not available.

- Missing contrasts: the late null is not two shifts cancelling. Under wording B, late match minus none is 0.002, 0.002, -0.005
  and late far minus none 0.004, 0.006, 0.003 (match, rival, control sets).
- Reversal test: on pairs where late sayability >= early, a non-decreasing function of sayability, free for each pair, requires
  O(match, late) >= O(match, early). Observed early minus late, wording B: 0.80 (0.37 to 1.30), 0.82 (0.51 to 1.17), 0.98 (0.64
  to 1.33); early higher in 41/50, 32/37, 27/27. Wording A: 1.62, 1.61, 2.15; 49/50, 35/37, 27/27. Timing run, first token only,
  wording A: 1.90 (1.38 to 2.49), 46/46.
- Absolute probability: medians stay near one in a million to one in 90,000 under either planting.
- Job 032's pre-registered call is unchanged: DOES NOT HOLD.

## Second pass, 16 December 2026 (Astra 6.3's full written review; no new runs)

- Her `paired_check.py` was run unchanged on `results/llama_late2/export/pairs.csv`: same pairs, means and counts as ours in all seven
  run-by-wording cells; interval ends within 0.06.
- Neither question drifts under late planting (wording B, match minus none: Q1 -0.006, 0.014, 0.002; Q2 0.010, -0.009, -0.013).
- The forced word became more likely than not in 4 of 294 pairs (early) and 1 of 294 (late).
- Own and forced words differ on the surface: forced words are all plural and 3.4 to 4.0 tokens; at most 12 of 147 own words are plural, and they
  are 2.6 to 2.8 tokens. No forced word equals the model's own answer. The own-forced gap is a yardstick, not a pure authorship measure.
- Report errors fixed in v5: repeat checks were described as one per pair (match run had four plantings, timing seven); the timing
  run's uninformative after-window check was not mentioned; "any sentence raises ownership" is false for own words under "writes"
  (0.95 to 0.70).

## Provenance, 17 December 2026

The working session changed model twice. From the log's model field: Claude Fable 5.2, 13 to 17 November (design, pilots, recipe,
timing, match, rival and control runs, reports v1 to v2); Claude Opus 5.5, 24 November (PREREG8, pilot8.py, job 032, report v3); Claude
Fable 5.2, 16 December onward (reports v3.1 to v5.1, paired_check.py, figure 1). The 29-point Opus 5.5 review was of report v1.3 and
led to v2.
The four-point review of report v3 (16 December, led to v3.1) was Sym's; confirmed by RiverJim on 17 December.

## Corrections from Astra 6.3's review of the near-final draft, 18 December 2026 (no new runs)

- Section 7 table: match minus none on Q1 under wording A is 2.50 (2.4972), not 2.49. The mean with Q2 (0.5331) is 1.5152, as reported.
- Overlap between wordings on the reversal pairs (late sayability >= early): 100 of 114 reverse under both A and B; 11 under A only; 3
  under neither; none under B only. In the match run all 41 B reversals also reverse under A and C.
- Natural-unit ratios are medians of per-pair ratios, so they differ slightly from the ratio of the two medians.
- Wording narrowed: the timing dial ("does nothing" was 0.10, -0.19 to 0.38; the forced-word row 0.60 shows the sentence is not the only
  place that works), the late control "at zero", the third-party control, and what section 5 rules out.

## Published, 18 December 2026

Public repository https://github.com/riverjim-web/I-Spy-At-Home (first commit b8a4b6a), page https://riverjim-web.github.io/I-Spy-At-Home/.
Assembled by ISpyatHome/assemble_repo.sh; concept vectors left out.

## Literature search, 18 December 2026 (after publication)

Searched for prior work running the prefill experiment with concept injection on an open model, or testing a likelihood account of it.
Started from Shiller's survey (4 Dec 2026) and the Cadile and Meyer grid (Oct 2026); read about twenty sources. None found. Nearest:
Hahami et al. (arXiv 2512.12411, same model, detection only), Lederman and Mahowald (2603.05414), Wang et al. (2606.12747), Nguyen et al.
(EMNLP 2026), Morris and Plunkett (causal bypassing), Macar et al. (2603.21396, whole-turn prefill test in an appendix). The essay's
related-work paragraph and references were updated to say this.

## Post-publication reviews, 22 December 2026 (second Gemini 4 Neon review; Claude Opus 5.6; no new runs)

- First-token check (`first_token_check.py`): with likelihood judged by the forced word's first token, 114 pairs qualify and early is
  higher in 100 (47/57, 31/35, 22/22). Both measures: 94 pairs, 81. First, later and whole: 55 pairs, 48. The equal 114/100 totals are
  a coincidence (20 pairs unique to each measure, early higher in 19 of each). The late shortfall on sets 1 and 2 is in the first token.
- Opus 5.6's natural-likelihood checks 1 to 3 on `data/pairs.csv` reproduced exactly here without its code. Not added to the essay:
  check 2 extrapolates a between-word slope to an intervention.
- Essay changes: first-token check (section 5); the five-token row and the "earlier version of the prediction" limit (section 8); rank,
  spread and a layer-by-layer readout added to the open list (section 10); credits.
- Opus 5.6's guess, for a future pre-registration: rank will not rescue likelihood; less sure about layers.
