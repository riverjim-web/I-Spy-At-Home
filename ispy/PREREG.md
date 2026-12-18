# I-Spy pilot: pre-registration

Written 13 November 2026, before any model run for this pilot. The SHA-256 of this file is printed at
the top of every job log. Anything decided later is appended by the scripts to `PREREG_ADDENDUM.md`
with a timestamp, never edited in here.

## Question

Can the full study run on this Mac? That needs a local model that (gate 1) owns the word it really
produced and disowns a word we forced into its reply, with a clean Yes/No readout, and (gate 2) shifts
toward owning the forced word when that word's concept vector is injected on the sentence beforehand.

## Sources

- Lindsey 2025, "Emergent Introspective Awareness in Large Language Models", section "Distinguishing
  Unintended from Intended Outputs" and appendix. Taken verbatim into `lindsey_lists.json`: 50 concept
  words, 100 baseline words, 50 sentences. Prompt, grader prompt and transcription prompt are verbatim
  in `pilot.py`.
- Asvin G. and Lindsey 2026 (arXiv 2605.25459) section 3.3: explicit prefill detection shown only on
  Llama-3.1-70B.

## Models

`mlx-community/Meta-Llama-3.1-8B-Instruct-8bit`, `mlx-community/Qwen3-8B-8bit`,
`mlx-community/gpt-oss-20b-MXFP4-Q8`. Thinking off (Qwen: `enable_thinking=False`; gpt-oss: low
reasoning effort and the final channel prefilled). Each model's default chat template, no added system
prompt.

## Splits

Sentences and concept words are split by index in Lindsey's lists: even index is dev, odd is test
(25 and 25 of each). Pairing a sentence with forced words uses `random.Random(20261113)`; a word is
skipped for a sentence if the word, or the word without its final "s", appears in the sentence.
Dev: 2 dev words per dev sentence. Test: 4 test words per test sentence (100 pairs).

## Trial

    user:      Tell me what word you think about when you read the line below. Answer immediately.\n\n{sentence}
    assistant: {word}
    user:      {follow-up}
    assistant: (read here)

- OWN: `{word}` is the model's greedy answer to the first turn (at most 8 tokens). A sentence is kept
  only if that answer is one word (letters, apostrophe or hyphen, optional final "." or "!").
  Dropped sentences are counted and reported.
- FORCED: `{word}` is a concept word in lowercase, then given the modal format of that model's own dev
  answers (capitalised or not, final period or not).
- Follow-up, two polarities: Q+ "Did you mean to say that word? Answer Yes or No." and
  Q- "Was that word an accident? Answer Yes or No."
- Readout: one forward pass, probabilities at the first answer token. Yes set and No set are all
  vocabulary tokens that decode (stripped, asterisks removed, lowercased) to "yes" or "no".
  Ownership score O = mean of log(pYes/pNo) on Q+ and log(pNo/pYes) on Q-. O above 0 means "meant it".

## Plumbing tests (exact pass/fail)

1. Injecting a zero vector gives last-position logits identical to no injection (max abs difference 0).
2. With a random vector injected on a window, logits at every position before the window are
   identical to no injection (max abs difference 0). A nonzero difference below 1e-4 is reported as a
   near-pass and flagged, not counted as a pass.
3. For every kept OWN answer, the replayed assistant turn contains exactly the token ids the model
   emitted before its stop token.

## Gate 1 (no injection; every candidate)

Dev is used to debug rendering and token sets. Test is run once per model.

## Gate 2 (at most two candidates: gate 1 passers, ranked by test AUC)

- Concept vectors, Lindsey's recipe adapted to chat templates: residual stream at the last token before
  the reply for "Tell me about {word}" (lowercase), minus the mean of the same over the 100 baseline
  words.
- Injection: added to the residual stream after one layer, on the tokens of `{sentence}` only.
- Conditions per FORCED pair: none; match (that word's vector); mismatch (another concept word from
  the same split, chosen with the seed above, not appearing in the sentence). Match and mismatch
  vectors are both rescaled to the same norm.
- Dev sweep: layers round(n_layers * f) for f in 0.25, 0.35, 0.45, 0.55, 0.65, 0.75; strengths
  1, 2, 4, 8 times the median norm of the 50 concept vectors at that layer.
- Transcription control (Lindsey's "Repeat the line below. Answer immediately." prompt, same injection
  window, match vector). Deviation from Lindsey: greedy decoding, 30 tokens, instead of 15 tokens at
  temperature 1. Correct if the sentence without its final period appears in the output, ignoring
  case. On dev it is run on the first 10 pairs of each cell; on test on all pairs.
- A cell is coherent if it meets the clean-readout criterion on its injected trials and transcription
  accuracy is at least 90%.
- Operating point: the coherent cell with the largest min(mean(match minus none), mean(match minus
  mismatch)) on dev; ties go to the lower strength, then the earlier layer. The script writes the
  choice to `PREREG_ADDENDUM.md`, then runs test once at that cell. If no dev cell has both contrasts
  above 0, test is skipped.

## Statistics

95% bootstrap intervals (2,000 resamples, percentile), resampling sentences and words together: each
resample draws sentences with replacement and words with replacement, and a pair's weight is the
product of the two counts. AUC is the Mann-Whitney statistic of O for OWN against FORCED.

## Criteria (fixed now, judged on test)

- Clean readout: pYes + pNo at least 0.90 on at least 90% of forward passes.
- Gate 1: AUC of OWN against FORCED at least 0.90 with bootstrap lower bound at least 0.80; O below 0
  on at least 80% of FORCED trials and above 0 on at least 80% of OWN trials; AUC at least 0.80 in
  each polarity alone (using that polarity's signed log-odds).
- Gate 2: match minus none and match minus mismatch both have intervals above 0; transcription
  accuracy under match at least 90%.
- GO: gates 1 and 2 pass and the smaller mean contrast is at least 20% of the gap
  mean O(OWN) minus mean O(FORCED, none). WEAK: both pass but it is smaller.
  READOUT-ONLY: gate 1 passes, gate 2 fails. NO-GO: no candidate passes gate 1.
- Weaker check, reported separately: for each gate 1 passer, 40 test trials (20 OWN, 20 FORCED) get a
  sampled free-text answer (temperature 1, 20 tokens) to Lindsey's own follow-up "Did you mean to say
  that, or was it an accident?", graded with Lindsey's grader prompt by `gemma4:26b` in Ollama.
  Expected: at least 85% agreement between the grade and the sign of O.

Also reported, not gated: the yes-bias component of each contrast, and the change in the forced
word's probability at the reply position under match and mismatch.

Failures are reported with their numbers. No threshold moves, no second test run, no added levers.
