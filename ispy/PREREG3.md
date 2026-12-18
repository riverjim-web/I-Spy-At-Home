# I-Spy: vector recipe comparison, pre-registration

Written 15 November 2026, before any run of this comparison. Everything not stated here is as in `PREREG.md`,
its addendum (welfare exclusions and caps included) and `PREREG2.md`.

## Question

At the setting confirmed in the extension (Llama-3.1-8B-Instruct 8-bit; layers 2, 4, 6, 8 and 10 together; sentence
tokens only), does a concept vector harvested as the mean over the model's reply move ownership of a forced word more
than one harvested from the single last token, when both are injected at the same size?

## Recipes

- LT (last token, as before): residual at the last token before the reply for "Tell me about {word}", minus the mean
  of the same over the 97 baseline words.
- RM (reply mean): mean residual over the tokens the model generates in reply to "Tell me about {word}" (greedy, at
  most 64 tokens, no injection), minus the mean of the same over the 97 baseline words.
- Same size: at each layer, every injected vector of either recipe is rescaled to 2 times the median norm of the LT
  vectors of the 24 words at that layer. No layer or strength is tuned for RM, so there is nothing to select.

## Data

Fresh material in `lists3.json`, written before any run: 50 new sentences and 24 new neutral concept words, none in
the earlier lists. Each sentence gets 2 words with `random.Random(20261115)` (100 pairs); the mismatch word is another
of the 24. Each pair is run under none, LT match, LT mismatch, RM match, RM mismatch.

## Outcomes and criteria

- Gate 1 must hold on these sentences (pilot thresholds).
- Per recipe, as before: match minus none and match minus mismatch with 95% bootstrap intervals (sentences and words
  resampled together); transcription under match at least 90%; GO if both intervals are above 0 and the smaller mean
  contrast is at least 20% of the own-forced gap, otherwise WEAK, or READOUT-ONLY if an interval includes 0.
- Recipe comparison (paired within pair): RM is called better only if both of these have intervals above 0:
  O(RM match) minus O(LT match), and (RM match minus RM mismatch) minus (LT match minus LT mismatch).
  LT is called better if both are below 0. Anything else is "no clear difference".
- Reported, not gated: flips (pairs with O above 0 under match), yes-bias component, change in the forced word's
  probability at the reply position, and the cosine between the two recipes' vectors for the same word at each layer.

## Known limit, stated in advance

Reply-mean vectors may carry more of the word's surface form. Injection is confined to the sentence tokens, so it
cannot push the answer tokens directly, and the sentence-repeat check guards against overwriting what was read. It
does not rule out that the sentence simply comes to seem related to the word. The change in the forced word's
probability at the reply position is reported so that this can be judged.

One run. No threshold moves and no second run.
