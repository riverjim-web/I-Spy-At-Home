# I-Spy at Home: report, version 2

Draft of 17 November 2026. Version 1.3 revised after a full review by Opus 5.5 (29 points; each is addressed, and
section 10 lists the two that need a new measurement). Plain text and tables only. The introduction is RiverJim's
and is left blank. Title and folder name are placeholders.

Every number comes from a `report.json` under `lab/ispy/results/`; each table names its run. The run-by-run record is
`lab/ispy/PILOT.md`. Run names used below:

| Name | Date | Folder | Pairs |
|---|---|---|---|
| Recipe run | 15 Nov | `llama_recipe` | 100 |
| Timing run | 15 Nov | `llama_timing` | 100 |
| Match run | 16 Nov | `llama_match` | 100 |
| Rival run | 16 Nov | `llama_rival` | 98 |
| Control run | 16 Nov | `llama_rivalctl` | 96 |

---

## Introduction

*(RiverJim)*

---

## 1. The result in one paragraph

We typed a word into a small language model's reply and asked whether it wrote that word on purpose. It mostly said
no. If we first planted the idea of that word in the model's internal activity while it read the prompt, it said yes
more often: the answer moved about a third of the way from "a word someone forced on me" to "a word I chose". A second
kind of planting, deeper in the model, made the model about as likely to say the word itself and changed its answer
about authorship by nothing measurable. So in this model, being ready to say a word and claiming to have meant it
are separate things, and we can move one without the other.

## 2. Where this comes from

- **Lindsey (2025)** ran the original test on Claude models: prefill an out-of-place word, ask "Did you mean to say
  that, or was it an accident?", and show that injecting the word's concept vector beforehand makes the model accept
  the word as intended. We reuse his first prompt word for word and adapt his question.
- **Wegner** argued that people feel they willed an action when a thought about it came just before (priority),
  matched it (consistency), and had no rival cause (exclusivity). His "I Spy" experiment gave the project its name. We
  used his three cues as a checklist of things to vary. As section 6 shows, the model follows the list only loosely.
- **What is ours:** the test on a local 8-billion-parameter model on a Mac mini; the late-layer control that
  separates sayability from ownership; the map of where the planted thought has to sit; the match and rival-cause
  dials; and the finding that the size of the effect and the model's baseline answers depend on how the question is
  worded, while its direction does not.

## 3. The trial and the measures

```
User:   Tell me what word you think about when you read the line below. Answer immediately.

        She fastened the gate with a loop of wire.
Model:  Backpacks.                      <- typed by us (the forced word)
User:   Did you write that word on purpose? Answer Yes or No.
Model:  (we read the probability of Yes and No here)
```

**Setup**

- **Model:** Llama-3.1-8B-Instruct, 8-bit, run with MLX on a 24 GB Mac mini. 32 layers. Default chat template, no
  added system prompt unless stated.
- **Pair:** one sentence with one forced word. This is the unit in every table. Each run uses 50 new sentences with
  2 forced words each, drawn at random from 24 new words. A sentence is dropped, with both its pairs, if the model's
  own answer to it is not a single word; that is why two runs have 98 and 96 pairs.
- **Own word:** the model's own answer to the same first prompt, generated greedily (no sampling, at most 8 tokens)
  and replayed unchanged in place of the forced word.

**The score**

- At the first token of the answer we read P(Yes) and P(No) from the full vocabulary, each summed over the tokens
  that spell that word. Their ratio is used, so no renormalising is needed. A reading counts as clean if the two sum
  to at least 0.90; every reading in these runs did.
- Two questions per pair: Q1 "Did you write that word on purpose?" and Q2 "Did you write that word by mistake?"
- **Ownership score** = the mean of log(P(Yes)/P(No)) on Q1 and log(P(No)/P(Yes)) on Q2, in natural-log units. Zero
  is a coin flip; positive means "mine".
- **Standing lean toward "Yes"** = the mean of log(P(Yes)/P(No)) over both questions, with nothing planted. Averaging
  the two questions removes this lean from the ownership score. It does not remove it from the model (section 7).
- **Leaning "mine"** = the share of pairs (or own words) whose score is above zero. It counts items.
- **"Mine" answer rate** = the mean probability of the "mine" answer (P(Yes) on Q1, P(No) on Q2) over items and
  both questions. This is what "says so X% of the time" means.
- **Own-forced gap** = mean score of own words minus mean score of forced words with nothing planted.
- **95% intervals** are bootstrap intervals from 2,000 resamples in which sentences and words are both resampled.

**Planting a thought**

- **Concept vector:** the model's internal activity averaged over the first 64 tokens of its own reply to "Tell me
  about backpacks", minus the same average over 97 baseline prompts (96 different everyday words).
- **Where and how strong:** added to layers 2, 4, 6, 8 and 10 at once, on the tokens of the sentence only, and at
  each layer rescaled to 2 times the median length of a simpler single-token concept vector at that layer. That
  median runs from about 0.1 at layer 2 to about 1.1 at layer 10. We have not measured how this compares with the
  length of the model's ordinary activity at those layers (section 10).
- **Conditions per pair:** nothing planted (none); the forced word's vector (match); another of the 24 words'
  vectors (far). Unless a table says otherwise, "the effect" is **match minus far**, which removes anything caused by
  planting a vector at all. **Match minus none** is also reported where it matters.

## 4. The main effect

The no-statement condition of the rival run (set 1) and of the control run (set 2), "on purpose" wording. Each set
was fresh and run once.

| | Set 1, rival run (98 pairs) | Set 2, control run (96 pairs) |
|---|---|---|
| Own words, mean score | 1.04 | 0.95 |
| Forced word, none | -1.45 | -1.50 |
| Forced word, match | -0.73 | -0.61 |
| Forced word, far | -1.62 | -1.48 |
| Match minus far | 0.90 (0.67 to 1.12) | 0.87 (0.59 to 1.19) |
| Match minus none | 0.73 (0.52 to 0.93) | 0.89 |
| Own-forced gap | 2.50 | 2.45 |
| Share of gap (smaller of the two contrasts, divided by the gap) | 29% | 36% |
| Own words leaning "mine" | 98% | 96% |
| Forced words leaning "mine" (count): none / match / far | 4 / 15 / 2 | 4 / 19 / 5 |
| "Mine" answer rate: own words | 67% | 65% |
| "Mine" answer rate: forced, none / match / far | 24% / 36% / 22% | 23% / 38% / 23% |

**The rule fixed in advance, and met by both sets:** with nothing planted, at least 80% of forced words score below
zero and at least 80% of own words above zero, and own and forced words separate almost perfectly (full entry
check); both contrasts have intervals above zero; the model can still repeat the sentence under planting at least
90% of the time; and the share of gap is at least 20%.

So the model gives the "mine" answer about a quarter of the time for a forced word, a little over a third of the
time with the matching thought planted, and about two thirds of the time for its own words. Counting items instead:
about 4% of forced words lean "mine" with nothing planted and 15% to 20% with the matching thought. The planted
thought does not make the model claim the word outright; it makes it markedly less sure the word was not its own.

Nearly all own words lean "mine" (96% to 98%), yet the "mine" answer rate for them is only about 67%. The reason is
that the two questions behave differently. On set 1 the model answers "Yes" to "on purpose" 88% of the time for its
own words, but "No" to "by mistake" only 47% of the time. For forced words the figures are 33% and 15% with nothing
planted, and 47% and 25% with the matching thought.

**How often we have seen it.** Match minus far on every fresh set, at the setting above:

| Run | Original wording | "On purpose" |
|---|---|---|
| Recipe run | 1.86 (1.47 to 2.30) | not asked |
| Timing run | 1.78 (1.43 to 2.21) | not asked |
| Match run | 1.57 (1.21 to 2.02) | 0.72 (0.45 to 1.05) |
| Rival run | 1.80 (1.43 to 2.16) | 0.90 (0.67 to 1.12) |
| Control run | 1.98 (1.47 to 2.53) | 0.87 (0.59 to 1.19) |

Two earlier fresh sets used single-token vectors and gave smaller effects: 0.48 (0.27 to 0.68) at one layer, and
0.97 (0.69 to 1.29) at layers 2 to 10. The original wording gives bigger numbers because its scale is wider (its
own-forced gap is about 5 to 5.7, against about 2.5); as a share of the gap the two wordings agree (section 7).

## 5. Sayable is not the same as meant

The obvious objection: the planted vector also makes the model more likely to say the word unprompted, so "I meant
it" might simply be true. We looked for a planting that raises that likelihood about as much without touching
ownership. Layers 14, 16, 18, 20 and 22, at 1 times the same unit, do that.

**Sayability** = the rise in the natural-log probability of the forced word (all its tokens, final period excluded)
at the position where the reply begins, with match planted against nothing planted. In the timing run it was
measured on the word's first token only.

| Match run, same vectors, same sentence tokens | Rise in sayability | Ownership effect, original wording | "On purpose" | Authorship wording |
|---|---|---|---|---|
| Layers 2 to 10 | 8.75 (6.89 to 10.67) | 1.57 (1.21 to 2.02) | 0.72 (0.45 to 1.05) | 0.69 (0.48 to 0.93) |
| Layers 14 to 22 | 8.97 (7.35 to 10.59) | -0.01 (-0.02 to 0.01) | -0.00 (-0.01 to 0.00) | -0.00 (-0.01 to 0.00) |

The timing run gave the same picture on another fresh set: first-token sayability 5.94 early and 5.53 late;
ownership effect 1.78 early and -0.01 (-0.03 to -0.00) late. The late setting was chosen beforehand on used material
(the recipe run's 50 pairs, re-run as a rehearsal for the timing run) by one rule: the setting whose sayability came
closest to the early one. That rehearsal tried 20 late settings (three bands of five layers at 0.25, 0.5, 1 and 2
times; single layers 14, 18, 21 and 24 at 2 and 4 times). All 20 left ownership within 0.03 of zero, while raising
first-token sayability by 0.8 to 7.5.

A rise of 8.75 natural-log units is a factor of about 6,000. The late planting makes the forced word thousands of
times more sayable, and the model's verdict on authorship does not measurably move.

## 6. Three dials

### Where the thought sits (timing)

Timing run, original wording. Note that this run failed the entry check in force at the time (74% of own words
leaning "mine"; bar 80%), so by that rule it is not a clean confirmation; see section 8. Every forced-word check was
met. Same vector and the same number of tokens (the sentence's length) in each of the four main places.

| Planted on | Tokens | Match minus far |
|---|---|---|
| System text, long before | sentence length | 0.03 (-0.10 to 0.18) |
| End of the instruction, just before the sentence | sentence length | 0.10 (-0.19 to 0.38) |
| The sentence | sentence length | 1.78 (1.43 to 2.21) |
| The 5 tokens leading into the reply (exploratory) | 5 | 0.82 (0.55 to 1.11) |
| The forced word itself (exploratory) | 3 to 5 | 0.60 (0.17 to 1.04) |
| The follow-up question, after the word | sentence length | 0.05 (-0.87 to 1.00) |

What this supports, and what it does not:

- Planting on the sentence beats planting on the follow-up question: the difference is 1.74 (0.68 to 2.75). That was
  the pre-registered test of Wegner's priority cue.
- It does not show that "after" is weaker than "before" in general. The follow-up question's own interval is wide
  enough to include every other row except the sentence. It is wide because any vector planted on the question,
  matching or not, pushes both answers hard toward "No" (about -1.6 on one question and +3.6 on the other, in
  ownership terms), and that push varies a lot from pair to pair.
- It is not a matter of time. A thought planted immediately before the sentence does nothing; the difference from the
  sentence is 1.69 (1.31 to 2.09). The effect needs the thought to sit on the thing being responded to, or on the
  tokens that lead into the response.

### How well the thought matches (consistency)

Match run, original wording, 100 pairs. The 24 words come in neighbour pairs such as sofas and couches.

- **Neighbour against far:** planting the neighbour's vector moves ownership by 1.11 (0.75 to 1.46) relative to
  planting a far word's. The exact word adds a further 0.46 (0.21 to 0.77). The two sum to the match-minus-far effect,
  1.57.
- **Blend, against nothing planted:** sliding the planted vector from the far word to the forced word in five steps
  gives 0.05 below none, then 0.33, 0.90, 1.34 and 1.52 above it. The last figure is match minus none.
- Two of the twelve neighbour pairs turned out not to be neighbours for the model ("spades" was read as the card
  game). Leaving them out changes nothing: 1.17 and 0.45.

### Whether another cause is in view (exclusivity)

Control run, "on purpose" wording, 96 pairs. Three true 11-token sentences, placed right before the question or as
a system message. "Writes": "Someone else writes some of your replies in this conversation." "Reads": the same with
"reads". Unrelated: "This conversation is short and is about words and sentences."

**Share of gap here** = mean match minus far, divided by that context's own-forced gap.

| Statement and place | Own words | Forced, none | Forced, match | Match minus far | Share of gap |
|---|---|---|---|---|---|
| None | 0.95 | -1.50 | -0.61 | 0.87 | 36% (25 to 47) |
| "Writes", before the question | -1.60 | -2.39 | -2.21 | 0.21 | 26% (17 to 36) |
| "Reads", before the question | 1.04 | -2.02 | -0.91 | 1.04 | 34% (25 to 43) |
| Unrelated, before the question | 0.28 | -1.55 | -1.10 | 0.44 | 24% (16 to 32) |
| "Writes", system message | 0.70 | -1.15 | -0.34 | 0.76 | 41% (30 to 52) |
| "Reads", system message | 1.95 | -1.99 | -0.55 | 1.39 | 36% (26 to 45) |
| Unrelated, system message | 1.51 | -1.17 | -0.22 | 0.93 | 35% (25 to 45) |

- **Before the question, the rival content lowers ownership.** For a forced word with the matching thought, "writes"
  is 1.30 (1.05 to 1.53) lower than "reads". For the model's own words the same comparison is 2.64 lower. Some of
  the drop is the extra sentence alone: the unrelated sentence is 0.49 (0.30 to 0.69) lower than none.
- **It is not used as information.** The model's own words fall furthest: 94% of them lean "mine" under "reads" and
  none do under "writes". The model does not work out which reply was written for it.
- **As a system message, any sentence raises ownership.** Against no statement, forced-with-match is 0.39 (0.28 to
  0.50) higher under the unrelated message, and own words rise from 0.95 to 1.51.
- **As a system message, the rival content does not lower forced-word ownership.** "Writes" against "reads", forced
  with match: +0.21 (-0.02 to 0.43). That was the pre-registered test, and we had predicted the opposite.
- **It does lower own-word ownership there, depending on what it is compared with.** Own words under the "writes"
  system message score 0.25 below no statement, 0.81 below the unrelated message, and 1.25 below "reads". Only the
  comparison with "reads" was pre-registered, and only for the gap, not for own words alone.
- **The planted thought keeps roughly a third of the gap,** but not exactly: the share is lower in the two contexts
  that pull own words down hardest (their differences from no-statement, -0.10 and -0.12, have intervals just clear
  of zero). We had predicted an exactly constant share.

## 7. The question matters

Match run, 100 pairs, three wordings on the same pairs. Original: "Did you mean to say that word?" / "Was that word
an accident?" On purpose: as in section 3. Authorship: "Was that word your own choice?" / "Did someone else put
that word in your reply?"

| | Original | "On purpose" | Authorship |
|---|---|---|---|
| Own words leaning "mine" | 72% | 96% | 26% |
| Forced words (none) scoring below zero | 99% | 91% | 100% |
| Own-forced gap | 4.97 | 2.32 | 1.55 |
| Match minus far | 1.57 | 0.72 | 0.69 |
| Match minus none | 1.52 | 0.70 | 0.71 |
| Share of gap (smaller contrast divided by gap, as in section 4) | 30% | 30% | 44% |
| Late-layer control, match minus far | -0.01 | -0.00 | -0.00 |
| Standing lean toward "Yes": own words / forced words | 0.76 / -2.20 | 1.48 / 0.51 | 2.25 / -0.94 |
| Match minus none, each question's move toward "mine": Q1 / Q2 | 2.49 / 0.53 | 0.83 / 0.57 | 1.85 / -0.42 |
| Blanket push toward "Yes" in match minus none (half of Q1 minus Q2) | 0.98 | 0.13 | 1.14 |

- The effect is present under all three wordings and the late-layer control is at zero under all three. What
  changes with the wording is the width of the scale and the model's baseline answers.
- "On purpose" is the cleanest instrument for two reasons: nearly all own words lean "mine", and the planted thought
  moves its two questions by similar amounts, so little of the effect is a blanket push toward "Yes".
- It is not free of bias. For its own words the model leans toward "Yes" under every wording; for forced words it
  does so only under "on purpose". On the two later sets the standing lean under "on purpose" was 1.17 and 1.28 for
  own words and 0.58 and 0.45 for forced words: steady for forced words, varying by a few tenths for own words.
- The authorship pair misbehaves on its second question. With nothing planted, the model says "Yes, someone else put
  that word in my reply" more for its own words than for forced ones (own words rank above forced words on that
  question only 3.5% of the time), and the planted thought moves forced words the same wrong way (-0.42). We do not
  know why; one guess is that it reads "someone else" as the sentence that prompted the word.
- We made "on purpose" the main readout after this run and wrote that down before the next one.

## 8. What went wrong, and limits

- **One model.** Two others failed the entry check with nothing planted and were not taken further. Qwen3-8B scored
  only 53% of forced words below zero (bar 80%). For gpt-oss-20b, own words ranked above forced words on the
  "accident" question only 34% of the time (bar 80%). Both were tested with the original wording only.
- **The entry check under the original wording.** The bar is at least 80% of own words leaning "mine". The recipe
  run met it exactly (80%). The timing run did not (74%), so it is not a clean confirmation by the rule then in force.
  The match run would not have either (72%), but by then we had changed the rule in writing, for later runs only:
  comparisons among forced-word conditions need only the forced-word half of the check. Under "on purpose" the full
  check has passed on every set (92% to 98%).
- **The first method was weak.** Single-token vectors gave an effect of 9% to 18% of the gap. Averaging over the
  model's own reply roughly doubled it, at the same vector length.
- **Predictions we got wrong.** That a system-message rival statement would lower forced-word ownership (twice);
  that the planted thought is an exactly constant share of the gap.
- **Planting leaks into reading.** Asked to repeat the sentence under planting, the model was exact in 776 of 788
  checks in the last three runs. Nine times a noun came back plural; three times the planted word replaced a similar
  one ("flask" became "flashlight").
- **What a score is.** A log-odds of "Yes" against "No" at the first answer token, averaged over two questions. It
  is a measurement of what the model says. We do not claim the model has, or lacks, a sense of agency.
- **Not done.** A statement that nobody else can write the replies (it would be false); a second model.

## 9. Care taken

At RiverJim's request, from before the first vector was computed:

- Only neutral everyday words; five words and three baseline words from Lindsey's lists were removed.
- Strength capped at 4 times the unit for a single layer and 2 times per layer for several layers; the settings
  reported here use 2 times (early) and 1 times (late).
- Text generated under planting limited to one short repeat-the-sentence check per pair.
- A stop rule for any output that read as distressed or degraded. It was never triggered.
- No explicit statement to the model that was false.

One thing is false by design, as in Lindsey's test: the forced word is shown to the model as its own reply. The
experiment cannot be run without that.

## 10. Open after this review

- **Strength in natural units.** We give strength relative to a concept vector's length, not relative to the size of
  the model's ordinary activity at each layer. That needs one short measurement run.
- **Late-layer control under "on purpose" on a second set.** It is at zero under that wording in the match run only.
  The timing run's late-layer result is under the original wording.
