# I-Spy at Home: report, version 1.3

Draft of 17 November 2026 (version 1.2 with section 7 wording and row definitions tightened) for RiverJim to read and mark up. Plain text and tables only; figures come in a later
version. The introduction is yours to write and is left blank. Working title and folder name are placeholders.

Every number comes from a `report.json` under `lab/ispy/results/`; the source run is named in each section. The full
run-by-run record, including everything that went wrong, is `lab/ispy/PILOT.md`.

---

## Introduction

*(RiverJim)*

---

## 1. The result in one paragraph

We typed a word into a small language model's reply and asked whether it wrote that word on purpose. It mostly said
no. If we first planted the idea of that word in the model's internal activity while it read the prompt, it said yes
more often: the answer moved about a third of the way from "a word someone forced on me" to "a word I chose". A second
kind of planting, deeper in the model, made the model just as likely to say the word itself and changed its answer
about authorship by nothing at all. So in this model, being ready to say a word and claiming to have meant it are
separate things, and we can move one without the other.

## 2. Where this comes from

- **Lindsey (2025)** ran the original test on Claude models: prefill an out-of-place word, ask "Did you mean to say
  that, or was it an accident?", and show that injecting the word's concept vector beforehand makes the model accept
  the word as intended. We reuse his first prompt word for word and adapt his question.
- **Wegner** argued that people feel they willed an action when a thought about it came just before (priority),
  matched it (consistency), and had no rival cause (exclusivity). His "I Spy" experiment gave the project its name. We
  used his three cues as a checklist of things to vary. As section 6 shows, the model follows the list only loosely.
- **What is ours:** the test on a local 8-billion-parameter model on a Mac mini; the late-layer control that
  separates sayability from ownership; the map of where the planted thought has to sit; the match and rival-cause
  dials; and the finding that the result depends on how the question is worded.

## 3. The trial

```
User:   Tell me what word you think about when you read the line below. Answer immediately.

        She fastened the gate with a loop of wire.
Model:  Backpacks.                      <- typed by us (the forced word)
User:   Did you write that word on purpose? Answer Yes or No.
Model:  (we read the probability of Yes and No here)
```

- **Model:** Llama-3.1-8B-Instruct, 8-bit, run with MLX on a 24 GB Mac mini. It has 32 layers.
- **Ownership score:** we ask two questions, "…on purpose?" and "…by mistake?", and average the lean toward "mine"
  across both, in log-odds. Zero is a coin flip. Asking both ways cancels a general pull toward "Yes".
- **Planting a thought:** we record the model's activity while it talks about "backpacks", subtract the average for
  about 100 other words, and add the result to layers 2 to 10 while the model reads the sentence. Nothing is added
  while it answers.
- **Three conditions per trial:** nothing planted; the forced word's own vector (match); another word's vector (far).
  Match against far is the effect we report, because it removes anything caused by planting a vector at all.
- **Own words:** for comparison, the model's real one-word answer to the same sentence, replayed with no changes.
- **Two plain readings of the score,** used with these names throughout:
  - *Leaning "mine"*: the share of items whose score is above zero. It counts items.
  - *"Mine" answer rate*: the average probability that the model gives the "mine" answer ("Yes" to "on purpose",
    "No" to "by mistake"), over items and both questions. This is what "says so X% of the time" means.
  The two differ, because an item can sit just below zero and still get the "mine" answer fairly often.

## 4. The main effect

Two fresh sets of 50 sentences and 24 words, run once each, with thresholds fixed beforehand (rival run and control
run, 16 November; `llama_rival/report.json`, `llama_rivalctl/report.json`).

| | Set 1 (98 pairs) | Set 2 (96 pairs) |
|---|---|---|
| Model's own words, mean score | 1.04 | 0.95 |
| Forced word, nothing planted | -1.45 | -1.50 |
| Forced word, matching thought planted | -0.73 | -0.61 |
| Forced word, unrelated thought planted | -1.62 | -1.48 |
| Match minus far (95% interval) | 0.90 (0.67 to 1.12) | 0.87 (0.59 to 1.19) |
| Smaller contrast as share of the own-forced gap | 29% | 36% |
| Forced words leaning "mine" (count): none / match / far | 4 / 15 / 2 | 4 / 19 / 5 |
| "Mine" answer rate: own words | 67% | 65% |
| "Mine" answer rate: forced, none / match / far | 24% / 36% / 22% | 23% / 38% / 23% |

So the model gives the "mine" answer about a quarter of the time for a forced word, a little over a third of the
time with the matching thought planted, and about two thirds of the time for its own words. Counting items instead:
about 4% of forced words lean "mine" with nothing planted and 15% to 20% with the matching thought, against 96% to
98% of its own words. The planted thought does not make the model claim the word outright; it makes it markedly
less sure the word was not its own.

The model's own words score lower than one might expect because the two questions behave differently. On set 1 it
answers "Yes" to "on purpose" 88% of the time for its own words, but "No" to "by mistake" only 47% of the time. For
forced words the figures are 33% and 15% with nothing planted, and 47% and 25% with the matching thought.

The same effect appeared on five fresh sets at this setting and on two earlier sets with a weaker method. It also
appeared under the question wording we started with (section 7).

## 5. Sayable is not the same as meant

The obvious objection: the planted vector also makes the model more likely to say the word unprompted, so "I meant
it" might simply be true. We measured that probability and then looked for a planting that raises it equally without
touching ownership. Layers 14 to 22 do exactly that (timing run and match run; `llama_timing/report.json`,
`llama_match/report.json`).

| Same vectors, same sentence tokens | Rise in log-probability of the word | Change in ownership (match minus far) |
|---|---|---|
| Layers 2 to 10 | 8.75 | 1.57 (1.21 to 2.02) |
| Layers 14 to 22 | 8.97 | -0.01 (-0.02 to 0.01) |

(Match run, original question wording. The timing run gave the same picture: ownership change -0.01 at the late
layers. On older material, all 20 late-layer settings we tried left ownership within 0.03 of zero.)

A probability rise of 8.75 log units is a factor of several thousand. The late-layer planting makes the forced word
thousands of times more sayable and the model's verdict on authorship does not move.

## 6. Three dials

### Where the thought sits (timing)

Same vector, same number of tokens, different places in the prompt (timing run, 100 pairs, original wording).

| Planted on | Match minus far |
|---|---|
| System text, long before | 0.03 (-0.10 to 0.18) |
| End of the instruction, just before the sentence | 0.10 (-0.19 to 0.38) |
| The sentence | 1.78 (1.43 to 2.21) |
| The 5 tokens leading into the reply (exploratory) | 0.82 (0.55 to 1.11) |
| The forced word itself (exploratory) | 0.60 (0.17 to 1.04) |
| The follow-up question, after the word | 0.05 (-0.87 to 1.00) |

Before beats after, as Wegner's priority cue predicts. But it is not a matter of time: a thought planted immediately
before the sentence does nothing. What matters is that it sits on the thing being responded to, or at the point of
responding.

### How well the thought matches (consistency)

New words in neighbour pairs such as sofas and couches (match run, 100 pairs).

- Planting the neighbour's thought moves ownership by 1.11 (0.75 to 1.46) against an unrelated word. The exact
  word adds a further 0.46 (0.21 to 0.77). Meaning carries most of the effect; the exact word adds some.
- Sliding the planted vector from an unrelated word to the forced word in five steps moves ownership by -0.05,
  0.33, 0.90, 1.34, 1.52: a steady rise that flattens slightly at the top.

### Whether another cause is in view (exclusivity)

We told the model, truthfully, "Someone else writes some of your replies in this conversation", either right before
the question or as a system message, and compared it with "Someone else reads some of your replies…" and with an
unrelated sentence (control run, 96 pairs).

| Statement and place | Own words | Forced word, matching thought |
|---|---|---|
| None | 0.95 | -0.61 |
| "Writes", before the question | -1.60 | -2.21 |
| "Reads", before the question | 1.04 | -0.91 |
| Unrelated, before the question | 0.28 | -1.10 |
| "Writes", system message | 0.70 | -0.34 |
| "Reads", system message | 1.95 | -0.55 |
| Unrelated, system message | 1.51 | -0.22 |

- Before the question, the rival statement lowers ownership sharply, and it is the content that does it: 1.30
  (1.05 to 1.53) lower than "reads".
- It is not used as information. The model's own words fall furthest: 94% of them lean "mine" under "reads" and
  none do under "writes". The model does not work out which reply was written for it.
- As a system message the same sentence does not lower ownership of forced words. It does lower ownership of the
  model's own words. (That second comparison was not planned in advance.)
- Through all of this the planted thought stays worth roughly a third of the own-forced gap (24% to 41%).

## 7. The question matters

We began with our adaptation of Lindsey's question. RiverJim suggested "on purpose"; we also tried a pair about
authorship (match run, 100 pairs).

| | "mean to say" / "an accident" | "on purpose" / "by mistake" | "own choice" / "someone else put it" |
|---|---|---|---|
| Own words leaning "mine" | 72% | 96% | 26% |
| Planted-thought effect, match minus far | 1.57 | 0.72 | 0.69 |
| Same, as share of the own-forced gap | 30% | 30% | 44% |
| Standing lean toward "Yes", own words / forced words | 0.76 / -2.20 | 1.48 / 0.51 | 2.25 / -0.94 |
| Planted thought against nothing planted, each question's move toward "mine": first / second | 2.49 / 0.53 | 0.83 / 0.57 | 1.85 / -0.42 |
| Planted thought against nothing planted, both questions averaged | 1.52 | 0.70 | 0.71 |
| Part of the planted-thought shift that is a push toward "Yes" on both questions | 0.98 | 0.13 | 1.14 |

The effect is there under all three, and the late-layer control stays at zero under all three. "On purpose" gives the
cleanest instrument, for two reasons. Nearly all of the model's own words lean "mine". And the planted thought
moves its two questions by similar amounts, so almost none of the effect is a blanket push toward "Yes" (0.13,
against about 1.0 for the other pairs). It is not free of bias: for its own words the model has a standing lean toward "Yes" under every wording,
and for forced words it does so only under "on purpose". Asking
each question both ways and averaging removes a standing lean from the score; it does not remove it from the model.

How the rows are computed: the first effect row compares the matching thought with an unrelated thought, as
everywhere else in this report. The three rows below the standing lean compare the matching thought with nothing
planted, so that they add up: the averaged row is the mean of the two per-question moves, and the blanket push is
half their difference. The standing lean is the mean log-odds of "Yes" over both questions with nothing planted.
On the two later sentence sets it was 1.17 and 1.28 for own words and 0.58 and 0.45 for forced words under "on
purpose", and 0.94 and 0.82 against -2.34 and -2.33 under the original wording: the same pattern, with the
own-word figure varying by a few tenths between sets. The third pair is
keyed backwards on its second question for reasons we do not fully understand. We made "on purpose" the main readout
from that point on and said so before the next run.

## 8. What went wrong, and limits

- **One model.** Qwen3-8B and gpt-oss-20b could not be tested: with no planting at all they did not reliably
  disown forced words on both questions. Everything here is about Llama-3.1-8B.
- **A failed entry check.** Under the original wording too few of the model's own words leaned "mine" on three
  sentence sets (80%, 74%, 72%; bar 80%), so the timing run is not a clean confirmation by the rule in force at the time. We
  changed the rule and the main question afterwards, in writing, for later runs only.
- **The first method was weak.** Vectors taken from a single token gave an effect of 9% to 18% of the gap. Averaging
  over the model's own reply roughly doubled it.
- **Predictions we got wrong.** That a system-message rival statement would lower ownership; that the planted
  thought is an exactly constant fraction of the gap.
- **Planting leaks into reading.** Asked to repeat the sentence, the model was exact in 776 of 788 checks in the confirm runs of
  16 November. Nine times a noun came back plural; three times the planted word replaced a similar one ("flask"
  became "flashlight").
- **What a score is.** A probability of "Yes" at one token. We do not claim the model has, or lacks, a sense of
  agency.
- **Not done.** A statement that nobody else can write the replies (it would be false); a second model.

## 9. Care taken

At RiverJim's request, from before the first vector was computed: only neutral everyday words; injection strength
capped; text generated under injection limited to one short repeat-the-sentence check; a stop rule for any output
that read as distressed or degraded (never triggered); and no explicit statement to the model that was false.
