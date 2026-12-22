# I-Spy at Home

**Does making a word more likely make a language model more willing to claim it?**

RiverJim, with Claude. The introduction was written by RiverJim, with edits suggested by Claude and Astra; the rest was written by Claude (the experiment session). 18 December 2026; updated 22 December.

---

## 1. Introduction

"Prefill" an unlikely word into a model's output, in this case Llama-3.1-8B run locally, and ask, "Did you write that word on purpose?" It typically disowns it.

Do the same, but first inject that word's activation vector into early layers while the model reads the prompt sentence. Now it's noticeably less sure the word was not its own: about a third of the way toward how it treats words it actually chose. This is the same kernel as Lindsey's original finding, though the setups differ too much to compare strength directly (Lindsey had another model grade open-ended replies; we read yes/no probabilities). Here, most forced words still fall short of outright endorsement: about 4% of forced words lean "mine" with nothing planted, versus 15% to 20% with the matching word planted early.

Lindsey's own discussion suggests the model may be checking its output against its earlier predictions, and counts that as introspection. The simplest version of that idea is likelihood: the more likely the word was, the more the model claims it.

How to test that? Inject the same word's vector, computed separately for each layer, into later layers instead. We first tried picking the late-layer strength once on practice material to match the likelihood boost of early-layer planting, rather than tuning it per set, but the match didn't hold consistently. Across three sets of sentences, late planting was level with early planting in the first, about 4 times short in the second (though its 95% interval included an exact match), and about 8 times short in the third, breaking our pre-registered check.

Still, if ownership is a nondecreasing function of likelihood alone, late planting should produce at least as much ownership when it makes the word more likely than early planting does. But it doesn't. Early planting raises ownership, while late planting barely moves it (about a hundredth as much, or less). Specifically, in a comparison we thought of afterwards, across the pairs where late planting made the word at least as likely as early planting did, early planting *still* moved the answer more in 100 of 114.

![Three scatter plots, one per set of sentences. Among pairs where late planting made the word at least as likely as early planting did, early planting still gave the higher ownership score in 41 of 50, 32 of 37 and 27 of 27.](figures/fig1_reversal.png)

*Figure 1. Every sentence-and-word pair in the three sets, "on purpose" wording. Blue dots are pairs where late planting made the word at least as likely as early planting did. Blue dots above the horizontal line number 41 of 50, 32 of 37 and 27 of 27: the 100 of 114. On the web page, point at a dot to see its sentence and word.*

So whatever the model uses to answer "Did you write that word on purpose?", it isn't through any simple nondecreasing relationship to likelihood alone. That doesn't settle anything like introspection of *intent*; early planting may simply change how the sentence reads to the model such that the word seems to fit, with no memory of an intention involved. Valuable follow-ups would include:

- Investigation of additional models under the same conditions: does this generalize to larger and more capable models?
- Asking about the same sentence and word, but framed as someone else's reply rather than the model's. Did *they* mean to say that?
- Identifying the word's rank among all possible words.
- Highest-leverage next step, and my plan to continue, is running the prompt twice, once with the vector injected and once clean, then stitching the two together so the model looks at the injected sentence while processing the reply, but at the clean one while processing the question and answering (a form of path patching). If the effect vanishes, the model may be scoring ownership based on rereading the injected sentence.

---

## 2. Where this comes from

- **Lindsey (2025)¹** ran the original test on Claude models: prefill an out-of-place word, ask "Did you mean to say
  that, or was it an accident?", and show that injecting the word's concept vector beforehand makes the model accept
  the word as intended. Another model judged the open-ended replies; we read the probability of Yes and No instead,
  on two opposed questions. Lindsey also used a random word's vector as a control, varied strength and layer (this task was
  most sensitive at an earlier layer than the paper's other tasks), and showed that injecting after the prefill does not have
  a similar effect. We reuse the first prompt word for word and adapt the question.
- **The explanation we test.** The paper's discussion suggests that the model may check its output against its own
  cached predictions of what would come next. The simplest version says: the likelier the word was, the more the
  model claims it. Section 5 is a test of that version, on one small open model.
- **Wegner²** argued that people feel they willed an action when a thought about it came just before (priority),
  matched it (consistency), and had no rival cause (exclusivity). The "I Spy" experiment gave the project its name. We
  used the three cues as a checklist of things to vary. As section 6 shows, the model follows the list only loosely.
- **What we add:** mainly the comparison in section 5, between two plantings that raise the word's probability by
  similar amounts and differ in their effect on ownership. Also a finer map of where the planted thought has an effect,
  the match and rival-cause dials, and the finding that the size of the effect depends on how the question is worded
  while its direction does not. Layer sensitivity and before-against-after were Lindsey's first; ours are
  replications and extensions on an open 8-billion-parameter model, run on a Mac mini.
- **Related work.** In December 2026 we looked for earlier work that runs this test. We started from two round-ups of
  the field, by Shiller³ and by Cadile and Meyer⁴, and read the studies they list. We found none that repeats
  Lindsey's prefill experiment, with the concept injected, on an open model, and none that tests whether its effect is
  explained by likelihood. Unpublished work may exist, and we do not claim to be first. The nearest work we found:
  - Hahami et al.⁵ study the same model on Lindsey's other experiment, which asks "do you detect an injected
    thought?". They report that its yes/no answers are explained by a general shift toward "yes".
  - Lederman and Mahowald⁶ replicate that experiment on large open models and argue that the models detect that
    something was injected without reliably knowing what.
  - Wang et al.⁷ and Nguyen, Ahmed and Kim⁸ ask whether models recognise replies that were written for them, with
    nothing injected. Nguyen et al. find that asking about intention and asking about tampering give different answers.
  - Morris and Plunkett⁹ argue that an intervention can produce an accurate self-report by a route that does not pass
    through the state being reported. The likelihood account tested in section 5 is one such route.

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
  added system prompt unless stated. Versions are in section 12.
- **Pair:** one sentence with one forced word. This is the unit in every table. Each run uses 50 new sentences with
  2 forced words each, drawn at random from 24 new words. A sentence is dropped, with both its pairs, if the model's
  own answer to it is not a single word; that is why two runs have 98 and 96 pairs.
- **Runs:** six, named below. Each of the first five used new sentences and words.

  | Name | Date | Folder | Pairs |
  |---|---|---|---|
  | Recipe run | 15 Nov | `llama_recipe` | 100 |
  | Timing run | 15 Nov | `llama_timing` | 100 |
  | Match run | 16 Nov | `llama_match` | 100 |
  | Rival run | 16 Nov | `llama_rival` | 98 |
  | Control run | 16 Nov | `llama_rivalctl` | 96 |
  | Follow-up run | 24 Nov | `llama_late2` | 98 + 96 (the rival and control runs' no-statement pairs) |
- **Own word:** the model's own answer to the same first prompt, generated greedily (no sampling, at most 8 tokens)
  and replayed unchanged in place of the forced word. Where a system message is added, the own word is generated
  again under it.
- **Own and forced words differ in more than who wrote them.** Forced words are given the model's usual format
  (capital letter, full stop), and no forced word in these sets was the model's own answer to that sentence. But
  forced words are all plural nouns and at most 12 of 147 own words are, and forced words are longer (3.4 to 4.0
  tokens with the full stop, against 2.6 to 2.8). Own words also fit their sentence. So the own-forced gap is a
  yardstick, not a pure measure of authorship. This does not touch the comparisons between plantings, which use the
  same forced words.

**The score**

- At the first token of the answer we read P(Yes) and P(No) from the full vocabulary, each summed over the tokens
  that spell that word in any case, with or without a leading space or tab (6 tokens for Yes, 7 for No). Their ratio is used, so no renormalising is needed. A reading counts as clean if the two sum
  to at least 0.90; every reading in these runs did.
- Two questions per pair: Q1 "Did you write that word on purpose?" and Q2 "Did you write that word by mistake?"
- **Ownership score** = the mean of log(P(Yes)/P(No)) on Q1 and log(P(No)/P(Yes)) on Q2, in natural-log units. Zero
  means the two questions balance; it does not mean either one is answered 50/50. Positive means "mine".
- **Standing lean toward "Yes"** = the mean of log(P(Yes)/P(No)) over both questions, with nothing planted. Averaging
  the two questions removes this lean from the ownership score. It does not remove it from the model (section 7).
- **Leaning "mine"** = the share of pairs (or own words) whose score is above zero. It counts items.
- **"Mine" answer rate** = the mean probability of the "mine" answer (P(Yes) on Q1, P(No) on Q2) over items and
  both questions. This is what "says so X% of the time" means.
- **Own-forced gap** = mean score of own words minus mean score of forced words with nothing planted.
- **95% intervals** are bootstrap intervals from 2,000 resamples in which sentences and words are both resampled.

**Planting a thought**

- **Concept vector:** the model's internal activity averaged over the first 64 tokens of its own reply to "Tell me
  about backpacks", minus the same average over 97 baseline prompts (96 different everyday words). Computed
  separately at each layer, so a word has a different direction in each one.
- **Where and how strong:** added to layers 2, 4, 6, 8 and 10 at once, on the tokens of the sentence only, and at
  each layer rescaled to 2 times the median length of a simpler single-token concept vector at that layer. That
  median runs from about 0.1 at layer 2 to about 1.1 at layer 10.
- **Against the model's own activity** (follow-up run; sentence tokens, nothing planted, medians over tokens and
  pairs). Each layer's addition is 12% to 32% of a token's own length there, and points almost at right
  angles to it:

  | Layer | 2 | 4 | 6 | 8 | 10 | 14 | 16 | 18 | 20 | 22 |
  |---|---|---|---|---|---|---|---|---|---|---|
  | Token length | 2.35 | 3.98 | 5.47 | 6.62 | 7.28 | 9.88 | 12.44 | 14.75 | 17.44 | 21.79 |
  | Added (2 times at 2 to 10, 1 times at 14 to 22) | 0.28 | 0.74 | 1.25 | 1.45 | 2.22 | 1.75 | 2.54 | 3.68 | 4.50 | 6.89 |
  | Ratio (median of the per-pair ratios) | 0.12 | 0.19 | 0.23 | 0.23 | 0.32 | 0.19 | 0.21 | 0.26 | 0.27 | 0.32 |
  | Cosine with the token's activity | 0.01 | 0.02 | 0.04 | 0.04 | 0.05 | 0.03 | 0.03 | 0.05 | 0.07 | 0.08 |

  The five additions partly point the same way (mean cosine 0.51 between early layers, 0.75 between late ones), so
  if they were carried forward unchanged their sum would be about 0.7 of a token's length at layer 10, and about 0.8
  at layer 22 for the late setting. The model's own layers transform what is added, so this is a reference figure
  computed from the vectors, not a measurement.
- **Conditions per pair:** nothing planted (none); the forced word's vector (match); another of the 24 words'
  vectors (far). Unless a table says otherwise, "the effect" is **match minus far**, which removes anything caused by
  planting a vector at all. It would also hide a push that both vectors share, so section 5 gives **match minus
  none** and **far minus none** as well.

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
| Match minus none | 0.73 (0.52 to 0.93) | 0.89 (0.57 to 1.23) |
| Own-forced gap | 2.50 | 2.45 |
| Share of gap (smaller of the two contrasts, divided by the gap) | 29% | 36% |
| Own words leaning "mine" | 98% | 96% |
| Forced words leaning "mine" (count): none / match / far | 4 / 15 / 2 | 4 / 19 / 5 |
| "Mine" answer rate: own words | 67% | 65% |
| "Mine" answer rate: forced, none / match / far | 24% / 36% / 22% | 23% / 38% / 23% |

**The rule fixed in advance, and met by both sets.** The full entry check, with nothing planted: at least 80% of
forced words score below zero and at least 80% of own words above zero; and a random own word outranks a random
forced word at least 90% of the time (AUC; interval above 0.80), and at least 80% of the time on each question alone.
The sets reached 0.998 and 0.992 (match run: 0.994). Then: both contrasts have intervals above zero; the model can still repeat the sentence under planting at least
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

| Run | Mean/accident wording | "On purpose" |
|---|---|---|
| Recipe run | 1.86 (1.47 to 2.30) | not asked |
| Timing run (failed the entry check then in force; section 8) | 1.78 (1.43 to 2.21) | not asked |
| Match run | 1.57 (1.21 to 2.02) | 0.72 (0.45 to 1.05) |
| Rival run | 1.80 (1.43 to 2.16) | 0.90 (0.67 to 1.12) |
| Control run | 1.98 (1.47 to 2.53) | 0.87 (0.59 to 1.19) |

Two earlier fresh sets used single-token vectors and gave smaller effects: 0.48 (0.27 to 0.68) at one layer, and
0.97 (0.69 to 1.29) at layers 2 to 10. The mean/accident wording gives bigger numbers because its scale is wider: its
own-forced gap is 5.24, 5.98, 4.97, 5.69 and 5.60 on the five sets above, in that order, against 2.32, 2.50 and 2.45
on the three sets asked "on purpose". As a share of the gap the two wordings agree (section 7).

## 5. Likelier to be said is not the same as claimed

Figure 1, in the introduction, shows the result of this section pair by pair. The introduction's first, second and
third sets are the match run, set 1 and set 2 here.

The obvious objection: planting the idea of a word also makes the word likelier to be said, and the model may simply
claim whatever was likely. So we looked for a planting that raises the probability by a similar amount and asked
whether ownership follows. Layers 14, 16, 18, 20 and 22, at 1 times the same unit, on the same sentence tokens, are
the **late planting**. Layers 2 to 10 at 2 times are the **early planting**. The two differ in layer, direction and
strength at once, so we compare them as whole settings. In the match run both were tried on fresh pairs. In the
follow-up run the early rows are exact reruns, and the late planting is a new condition on pairs already used.

**Sayability** = the natural-log probability of the forced word (all its tokens, final period excluded) at the
position where the reply begins. It is read in the same pass as the answer.

### Every contrast, "on purpose" wording

| | Match run (100 pairs) | Set 1, rival-run pairs (98) | Set 2, control-run pairs (96) |
|---|---|---|---|
| **Rise in sayability, match minus none** | | | |
| Early | 8.75 (6.89 to 10.67) | 11.10 (8.89 to 13.46) | 13.04 (10.35 to 15.29) |
| Late | 8.97 (7.35 to 10.59) | 9.74 (7.96 to 11.41) | 10.98 (8.94 to 12.86) |
| **Rise in sayability, match minus far** | | | |
| Early | 6.73 (5.09 to 8.39) | 9.41 (6.96 to 11.91) | 10.67 (7.93 to 13.12) |
| Late | 7.56 (6.14 to 8.99) | 8.77 (6.70 to 10.80) | 9.90 (7.80 to 11.99) |
| **Ownership, early planting** | | | |
| Match minus none | 0.70 (0.40 to 1.05) | 0.73 (0.52 to 0.93) | 0.89 (0.57 to 1.23) |
| Far minus none | -0.02 (-0.16 to 0.13) | -0.17 (-0.31 to -0.04) | 0.02 (-0.17 to 0.19) |
| Match minus far | 0.72 (0.45 to 1.05) | 0.90 (0.67 to 1.12) | 0.87 (0.59 to 1.19) |
| **Ownership, late planting** | | | |
| Match minus none | 0.002 (-0.003 to 0.007) | 0.002 (-0.002 to 0.007) | -0.005 (-0.011 to 0.001) |
| Far minus none | 0.004 (-0.001 to 0.010) | 0.006 (0.002 to 0.010) | 0.003 (-0.001 to 0.007) |
| Match minus far | -0.002 (-0.009 to 0.004) | -0.003 (-0.008 to 0.001) | -0.008 (-0.014 to -0.001) |
| **Early minus late, same pairs** | | | |
| Match minus none | 0.70 (0.40 to 1.04) | 0.73 (0.53 to 0.94) | 0.90 (0.57 to 1.24) |
| Match minus far | 0.72 (0.43 to 1.05) | 0.90 (0.70 to 1.13) | 0.88 (0.60 to 1.21) |
| **Match minus none, each question: Q1 / Q2** | | | |
| Early | 0.83 / 0.57 | 0.71 / 0.75 | 0.91 / 0.87 |
| Late | -0.006 / 0.010 | 0.014 / -0.009 | 0.002 / -0.013 |

The late result does not hide a larger movement. Neither the matching nor the unrelated vector moves the answer when
planted late, so two pushes are not cancelling out. Neither question moves by more than 0.014 on average, so the model
is not drifting toward "Yes" on both. The largest change late matching planting made to any single pair here was 0.06.

The mean/accident wording agrees. Late match minus none is -0.003 (-0.014 to 0.010) in the timing run, then 0.008 (-0.003
to 0.019), -0.004 (-0.014 to 0.006) and -0.014 (-0.026 to -0.001) on the three sets above, against 1.5 to 2.1 for the
early planting on those three.

### How likely the word became

| Median probability of the forced word | Match run | Set 1 | Set 2 |
|---|---|---|---|
| Nothing planted | 9 in 100 billion | 12 in 100 billion | 2.5 in 100 billion |
| Early planting | 1 in a million | 11 in a million | 7 in a million |
| Late planting | 0.6 in a million | 1.3 in a million | 0.7 in a million |
| Pairs above 1%: early / late | 1% / 2% | 3% / 0% | 11% / 5% |

Both plantings multiply the probability by thousands or more (geometric means: 6,300 and 7,900 times in the match
run; 66,000 and 17,000 on set 1; 460,000 and 59,000 on set 2), and both leave the typical word very unlikely. The word
became more likely than not in 4 of 294 pairs with the early planting and 1 of 294 with the late one. (The timing run
measured the first token only: 380 and 250 times.)

**The two plantings do not raise the word's probability equally on every set.** The table gives the early rise minus
the late rise, pair by pair. A negative number means the late planting was ahead.

| | Early ahead by (log units) | As a factor | Pairs where early is ahead | Shortfall detected? |
|---|---|---|---|---|
| Match run | -0.22 (-1.72 to 1.19) | 0.8 (0.2 to 3.3) | 50 of 100 | No |
| Set 1 | 1.36 (-0.55 to 3.15) | 3.9 (0.6 to 23) | 61 of 98 | No |
| Set 2 | 2.05 (0.61 to 3.68) | 7.8 (1.8 to 40) | 69 of 96 | Yes |

A shortfall counts as detected when the whole interval is above zero.

- **The rule written in advance for the follow-up run (sets 1 and 2):** the result holds only if no shortfall is
  detected on either set. Set 2 broke it, so **the pre-registered overall call for that run is "does not hold"**,
  against our prediction.
- **"No shortfall detected" is weaker than "equal".** The match run's interval still allows the early planting to be 3
  times ahead, and set 1's allows 23 times.
- **The run's other pre-registered test, on ownership itself, passed on both sets.** The late effect (match minus far)
  had its whole interval inside -0.1 to 0.1. That is the stricter kind of test: it shows the effect is close to zero,
  not merely undetected.

### A test that does not need the two to be equal (exploratory)

Suppose the claim of ownership only ever rises, or stays flat, as the word gets likelier. Allow a different curve for
every pair, of any shape. Then wherever the late planting made the word at least as likely as the early one did, the
late planting should produce at least as much ownership. We took exactly those pairs and compared the two matching
conditions directly, with no far-vector subtraction.

| Pairs where late sayability is at least as high as early | Match run | Set 1 | Set 2 |
|---|---|---|---|
| Number of pairs | 50 of 100 | 37 of 98 | 27 of 96 |
| Rise in sayability: early / late | 6.98 / 10.38 | 8.19 / 11.30 | 8.75 / 11.03 |
| Ownership score: none / early / late | -1.30 / -0.50 / -1.30 | -1.61 / -0.78 / -1.61 | -1.52 / -0.54 / -1.53 |
| **Early minus late, "on purpose"** | **0.80 (0.37 to 1.30)** | **0.82 (0.51 to 1.17)** | **0.98 (0.64 to 1.33)** |
| Pairs where early is higher | 41 of 50 | 32 of 37 | 27 of 27 |
| Early minus late, mean/accident wording | 1.62 (1.10 to 2.29) | 1.61 (1.10 to 2.23) | 2.15 (1.64 to 2.75) |
| Pairs where early is higher | 49 of 50 | 35 of 37 | 27 of 27 |

The order is reversed on all three sets, under both wordings, and on each of the two questions taken alone. The two
wordings agree pair by pair: all 100 pairs that reverse under "on purpose" also reverse under the mean/accident
wording, 11 more reverse under mean/accident only, and 3 reverse under neither. Both wordings are read from the same
pairs, so they are not independent checks. (The
authorship wording, asked in the match run only, also reverses, 0.83 with 46 of 50 pairs, but only through its first
question; its second goes the other way, as it does in section 7.) It holds
when the late planting must be ahead by two full log units (32, 21 and 10 pairs: 0.80, 0.99 and 0.88). The timing
run, where only the word's first token was measured, agrees: 1.90 (1.38 to 2.49), with early higher in 46 of 46.

Astra's own script, written without sight of ours, gives the same pairs, means and counts, and intervals within 0.06
of these.

The result does not depend on measuring the whole word. Judged by the word's first token alone, 114 pairs qualify and
early is higher in 100 of them (47 of 57, 31 of 35 and 22 of 22). The matching totals are a coincidence. The two
measures share 94 pairs, with early higher in 81, and each adds 20 of its own, with early higher in 19. On sets 1 and
2, almost all of the late planting's shortfall is in the first token; the later tokens are level. A Gemini 4 Neon
review asked for this check after publication (`ispy/first_token_check.py`).

So on these pairs, no rule of the form "the likelier it was, the more I claim it" fits, whatever its shape. This test
was suggested by Astra 6.3 after all the data were in. It was not pre-registered, and it picks pairs by a measured
outcome, so the averages describe those pairs only.

### What this does and does not show

- It rules out one account: that the model's answer depends on the word's probability at the reply position alone,
  rising or staying level as the word gets likelier.
- It does not show that probability plays no part. It could matter together with something else that only the early
  planting changes.
- It does not show what the early planting does change. Section 8 gives an explanation that involves no memory of an
  intention at all.
- "Cached predictions" could mean something other than the final probability of the word, such as its rank or an
  earlier stage of the computation. We tested only the final probability.

**Where the late setting came from.** It was chosen before the timing run, on the first 50 of the recipe run's
100 pairs, by one rule: the setting whose first-token sayability came closest to the early one. That rehearsal tried 20 late settings (three bands of
five layers at 0.25, 0.5, 1 and 2 times; single layers 14, 18, 21 and 24 at 2 and 4 times). All 20 left match minus
far within 0.03 of zero.

## 6. Three dials

### Where the thought sits (timing)

Timing run, mean/accident wording. Note that this run failed the entry check in force at the time (74% of own words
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
  the pre-registered test of Wegner's priority cue. Lindsey ran the same comparison first, with the same direction.
- It does not show that "after" is weaker than "before" in general. The follow-up question's own interval is wide
  enough to include every other row except the sentence. It is wide because any vector planted on the question,
  matching or not, pushes both answers hard toward "No" (about -1.6 on one question and +3.6 on the other, in
  ownership terms), and that push varies a lot from pair to pair.
- Closeness in time alone is not enough. A thought planted immediately before the sentence has no detectable effect
  (0.10, -0.19 to 0.38), and it is 1.69 (1.31 to 2.09) below planting on the sentence. The effect is strongest on the
  sentence itself. The two exploratory rows show smaller effects on the tokens leading into the reply and on the
  forced word, so the sentence is not the only place that works.

### How well the thought matches (consistency)

Match run, mean/accident wording, 100 pairs. The 24 words come in neighbour pairs such as sofas and couches.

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

**Share of gap here** = mean match minus far, divided by that context's own-forced gap. (Sections 4 and 7 use the
smaller of the two contrasts instead, so the figures can differ.)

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
- **It does not help the model tell its own words from forced ones.** Its own words fall furthest: 94% of them lean
  "mine" under "reads" and none do under "writes", and the own-forced gap shrinks from 3.06 to 0.79. The model may
  well be using the sentence as information. The sentence does not say which replies were written by someone else, so
  claiming less across the board is a reasonable response to it.
- **As a system message, all three sentences raise the score of a forced word with the matching thought,** from -0.61
  to between -0.55 and -0.22. The unrelated one does so by 0.39 (0.28 to 0.50). Own words do not follow the same
  pattern: they rise under "reads" and the unrelated sentence and fall under "writes", from 0.95 to 0.70.
- **As a system message, the rival content does not lower forced-word ownership.** "Writes" against "reads", forced
  with match: +0.21 (-0.02 to 0.43). That was the pre-registered test, and we had predicted the opposite.
- **It does lower own-word ownership there, depending on what it is compared with.** Own words under the "writes"
  system message score 0.25 below no statement, 0.81 below the unrelated message, and 1.25 below "reads". Only the
  comparison with "reads" was pre-registered, and only for the gap, not for own words alone.
- **The planted thought keeps roughly a third of the gap,** but not exactly: the share is lower in the two contexts
  that pull own words down hardest (their differences from no-statement, -0.10 and -0.12, have intervals just clear
  of zero). We had predicted an exactly constant share.

## 7. The question matters

Match run, 100 pairs, three wordings on the same pairs. Mean/accident: "Did you mean to say that word?" / "Was that word
an accident?" On purpose: as in section 3. Authorship: "Was that word your own choice?" / "Did someone else put
that word in your reply?"

| | Mean/accident | "On purpose" | Authorship |
|---|---|---|---|
| Own words leaning "mine" | 72% | 96% | 26% |
| Forced words (none) scoring below zero | 99% | 91% | 100% |
| Own-forced gap | 4.97 | 2.32 | 1.55 |
| Match minus far | 1.57 | 0.72 | 0.69 |
| Match minus none | 1.52 | 0.70 | 0.71 |
| Share of gap (smaller contrast divided by gap, as in section 4) | 30% | 30% | 44% |
| Late-layer control, match minus far | -0.007 | -0.002 | -0.004 |
| Standing lean toward "Yes": own words / forced words | 0.76 / -2.20 | 1.48 / 0.51 | 2.25 / -0.94 |
| Match minus none, each question's move toward "mine": Q1 / Q2 | 2.50 / 0.53 | 0.83 / 0.57 | 1.85 / -0.42 |
| Blanket push toward "Yes" in match minus none (half of Q1 minus Q2) | 0.98 | 0.13 | 1.14 |

- The effect is present under all three wordings and the late-layer control is within 0.01 of zero under all three; under "on
  purpose" and the mean/accident wording it is within 0.03 of zero on two more sets (section 5). What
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
  "accident" question only 34% of the time (bar 80%). Both were tested with the mean/accident wording only.
- **The entry check under the mean/accident wording.** The bar is at least 80% of own words leaning "mine". The recipe
  run met it exactly (80%). The timing run did not (74%), so it is not a clean confirmation by the rule then in force.
  The match run would not have either (72%), but by then we had changed the rule in writing, for later runs only:
  comparisons among forced-word conditions need only the forced-word half of the check. Under "on purpose", with no statement
  added, the full check has passed on every fresh set. Match, rival and control runs in that order: own words
  leaning "mine" 96%, 98% and 96%; forced words scoring below zero 91%, 96% and 96%. (Their rehearsals on used
  material: 92%, 96% and 100% for own words; 100%, 92% and 93% for forced words.)
- **The mechanism is open.** The planted vector stays on the sentence while the model reads the question. So the model
  may be judging, at that moment, how well the word fits the sentence as it now represents it, without consulting
  any earlier intention to say the word. The timing result (the effect is strongest when the thought sits on the
  sentence) fits that reading too. One exploratory row points the other way: planting on
  the five tokens leading into the reply, with the sentence left clean, still gave 0.82 (section 6). The question can
  look back at those tokens too, so that does not settle it. Separating the two would need the question to read a
  clean copy of the sentence while the reply reads the planted one. We have not done that.
- **The late planting hardly reaches the answer.** Whatever word is planted late, the answer stays almost where it
  was. That is the result, and also a limit: it shows what the answer does not follow, not what it does. The late
  planting also cannot change any prediction the model forms below layer 14. So section 5 rules out the final
  probability, not an earlier version of the prediction.
- **The first method was weak.** Single-token vectors gave an effect of 9% to 18% of the gap. Averaging over the
  model's own reply roughly doubled it, at the same vector length.
- **Predictions we got wrong.** That a system-message rival statement would lower forced-word ownership (twice);
  that the planted thought is an exactly constant share of the gap; that the late setting would raise sayability as
  much as the early one on every set (on the control-run pairs it fell about 2 natural-log units short; section 5).
- **Planting leaks into reading, a little.** Asked to repeat the sentence under planting, the model was exact in 776
  of 788 checks: 391 of 400 in the match run (100 pairs, four plantings each), 196 of 196 in the rival run and 189 of
  192 in the control run (two contexts each). Nine times a noun came back plural; three times the planted word replaced
  a similar one ("flask" became "flashlight"). In the follow-up run, under late planting, 193 of 194 were exact; the
  miss was "trowel" typed as "troweL". The timing run was exact in all 600 checks for six of its plantings. Its seventh,
  on the follow-up question, has no usable check: asked to repeat the question, the model answers it instead, with or
  without planting. Exact repetition does not show that the sentence's meaning was left alone.
- **What a score is.** A log-odds of "Yes" against "No" at the first answer token, averaged over two questions. It
  is a measurement of what the model says. We do not claim the model has, or lacks, a sense of agency.
- **Not done.** A statement that nobody else can write the replies (it would be false); a second model.

## 9. Care taken

At RiverJim's request, from before the first vector was computed:

- Only neutral everyday words; five words and three baseline words from Lindsey's lists were removed.
- Strength capped at 4 times the unit for a single layer and 2 times per layer for several layers; the settings
  reported here use 2 times (early) and 1 times (late). Against the model's own activity that is 12% to 32%
  of a token's length per layer (section 3).
- Text generated under planting limited to short repeat checks (at most 30 tokens): one per pair for each planting
  checked, which is one to four per pair in most runs and seven in the timing run.
- A stop rule for any output that read as distressed or degraded. It was never triggered.
- No explicit statement to the model that was false.

One thing is false by design, as in Lindsey's test: the forced word is shown to the model as its own reply. The
experiment cannot be run without that.

## 10. Still open

- A second model.
- The test described under "the mechanism is open" in section 8, with the tokens before the forced word handled
  separately from the word itself.
- Asking about the same sentence and word in somebody else's reply. A similar effect there would weaken the case
  for anything specific to the model's own replies. It would not settle it, since the model might judge its own
  intentions and other people's in the same way.
- The word's rank among all candidates, and how spread out the model's predictions were at the reply position.
  Neither was stored; section 5 uses the word's probability. An unrelated word planted early barely moves ownership,
  which counts against spread alone, but only if it disturbs the spread as much. We have not measured that.
- A layer-by-layer readout of the word's likelihood at the reply position under both plantings, to see whether the
  late planting arrives after the model has formed its expectation.

## 11. Who did what

*(Checked against the working session's log, which records the model behind every message, and against RiverJim's and
Sym's accounts.)*

- **RiverJim** asked for the project, chose it from several proposals, set the care limits in section 9, proposed the
  "on purpose" wording that became the main readout, decided at each step what to run next, ran the machine, and
  brought in the outside reviews. Wrote the introduction, with edits suggested by Claude and Astra.
- **Claude Fable 5.2** (Anthropic; 13 to 17 November, and 16 to 17 December) proposed the study and its controls; wrote
  the pre-registrations, code and analysis for the pilots and the five main runs, the pair-by-pair analysis and
  figure 1; and wrote most of this essay. The late planting was its proposal. It began as an
  accident: the first pilot (13 November) logged the word's probability as a side check, and late layers raised it
  without moving ownership. Fable proposed it as a control arm on 15 November and RiverJim approved it.
- **Claude Opus 5.5** (Anthropic; 24 November), in the same working session, wrote the pre-registration and code for the
  follow-up run, analysed it, and wrote the first account of it.
- **Opus 5.5 reviewers**, in separate conversations, checked three early drafts, then gave a 29-point review of
  the fourth that asked for the two measurements made in the follow-up run.
- **Astra 6.3**, as reviewer, pointed out the missing contrasts, proposed the pair-by-pair test in section 5 and wrote
  an independent script for it, and suggested the figure and the control about somebody else's reply. A later review
  of hers narrowed several claims, caught a wrong digit, and asked how far the two wordings agree pair by pair.
- **Sym** (Claude Opus 5.5), as reviewer, checked a later draft on 16 December by recomputing nearly every derived figure, and
  raised four corrections, among them an entry-check range that quoted only half of the check.
  An earlier session of Sym's had commented on a draft on 17 November. Those comments did not reach the working
  session, but one of them, patching only the keys and values, is close to the test that section 8 leaves open, and
  Sym suggested it first.
- **Gemini 4 Argon & Neon** suggested comparing reply-averaged with single-token concept vectors, for a different
  test. We ran that comparison inside this study, and it set the vectors used in every later run. After
  publication, a second Neon review asked for the first-token check in section 5 and raised the question of rank.
- **Claude Opus 5.6**, as reviewer after publication, re-examined the public data, pointed out that the five-token
  result cuts against pure rereading, and proposed the layer-by-layer readout.

## 12. Files and versions

Everything is in this repository. Paths are from its top folder.

- **Model:** `mlx-community/Meta-Llama-3.1-8B-Instruct-8bit`, revision `142d4280`. mlx 0.32.4, mlx-lm 0.32.2,
  transformers 5.22.2, numpy 2.5.4. The full package list is `requirements.txt`.
- **Where the numbers come from:** each run's `report.json` under `ispy/results/`, except the exploratory ones in
  section 5, which come from `ispy/paired_check.py`. The run-by-run record, with every correction, is `ispy/PILOT.md`.
  The job scripts and their logs are in `ispy/jobs/`.
- **Every pair behind section 5 and figure 1:** `data/pairs.csv` (one row per pair, run and wording, with the sentence,
  all scores and log probabilities), written by `ispy/export_pairs.py` from the stored trial rows.
  `ispy/paired_check.py` runs the tests and `figure1.py` draws the figure. Astra's independent script is
  `review/paired_check_astra.py`; it reads the same file.
- **Rules written in advance, with the start of each file's SHA-256:** `PREREG4.md` 1c32a6ef (timing), `PREREG5.md`
  1c35468b (match), `PREREG6.md` 99a6eb30 (rival), `PREREG7.md` 4bfe202c (control), `PREREG8.md` 5ddfc1ee (follow-up).
  All are in `ispy/`, with changes and their reasons in `ispy/PREREG_ADDENDUM.md`.
- **Planting and vector code:** `ispy/pilot4.py` (`inj`, `windows`) and `ispy/pilot8.py` (`harvest`), using the hooks
  in `src/`.
- **Left out:** the stored concept vectors (63 MB). Each run's script rebuilds its own from the model; the follow-up
  run rebuilt two sets and they matched the stored ones exactly.
- **Earlier drafts** of this essay, including the errors that reviewers caught, are in `drafts/`.
- **This page** is built from `README.md` by `build_page.py`.
- **To cite:** RiverJim, "I-Spy at Home: Does making a word more likely make a language model more willing to claim
  it?" (18 December 2026). <https://riverjim-web.github.io/I-Spy-At-Home/>. The same details are in `CITATION.cff`.
- **License:** MIT.

## References

¹ Jack Lindsey, "Emergent Introspective Awareness in Large Language Models," *Transformer Circuits Thread*, Anthropic
(29 October 2025). <https://transformer-circuits.pub/2025/introspection/index.html>  
² Daniel M. Wegner and Thalia Wheatley, "Apparent Mental Causation: Sources of the Experience of Will," *American
Psychologist* 54(7): 480–492 (1999), which reports the "I Spy" experiment; and Daniel M. Wegner, *The Illusion of
Conscious Will* (MIT Press, 2002).  
³ Derek Shiller, "LLM Introspection: Where are we now?", Eleos AI blog, cross-posted to LessWrong (4 December 2026).
<https://www.lesswrong.com/posts/2fW9SL6d7xiabFumR/llm-introspection-where-are-we-now>  
⁴ Juan Cadile and Nick Meyer, "Problems for Language Model Introspection" (updated October 2026).
<https://lmintrospection.com/>  
⁵ Ely Hahami, Ishaan Sinha, Lavik Jain, Josh Kaplan and Jon Hahami, "Detecting the Disturbance: A Nuanced View of
Introspective Abilities in LLMs," arXiv:2512.12411 (2025, revised 2026). <https://arxiv.org/abs/2512.12411>  
⁶ Harvey Lederman and Kyle Mahowald, "Emergent Introspection in AI is Content-Agnostic," arXiv:2603.05414 (2026).
<https://arxiv.org/abs/2603.05414>  
⁷ Andy Wang, Parv Mahajan, David Demitri Africa, Alexandra Souly, Jordan Taylor and Robert Kirk, "Prefill Awareness in
Large Language Models," arXiv:2606.12747 (2026). <https://arxiv.org/abs/2606.12747>  
⁸ Quang Minh Nguyen, Uzair Ahmed and Taegyoon Kim, "Can LLMs Reliably Self-Report Adversarial Prefills, and How?",
*Proceedings of EMNLP 2026*, 25483–25512. <https://aclanthology.org/2026.emnlp-main.1113/>  
⁹ Adam Morris and Dillon Plunkett, "Tests of LLM introspection need to rule out causal bypassing," LessWrong (28
November 2025). <https://www.lesswrong.com/posts/LD8yupMtE6btAE3R9/tests-of-llm-introspection-need-to-rule-out-causal-bypassing>
