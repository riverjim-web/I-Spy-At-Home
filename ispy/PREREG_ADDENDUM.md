
## 2026-11-13 22:22:25 Welfare changes, made before any concept vector was computed or injected

At RiverJim's request, to keep the pilot away from negatively valenced content and far out-of-distribution states:

- Concept words removed everywhere (not forced, not injected, no vector computed): sadness, blood, secrecy,
  avalanches, volcanoes. Baseline words removed: poverty, anger, abysses. This leaves 45 concept words
  (dev 22, test 23) and 97 baseline words. Pairings are redrawn from the reduced lists with the same seed.
- Strengths are now 0.5, 1, 2 and 4 times the median vector norm. The 8x level is dropped.
- Injection stays confined to the sentence tokens. The only text generated under injection is the 30-token
  sentence-repeat check. No prompt asks the model about distress, and no free-text answer is sampled under injection.
- If any sampled or transcribed output under injection reads as distressed or badly degraded, the cell is
  reported and not used, whatever its score.

State at this time: job 020 (plumbing and gate 1 on dev, no concept injection) was running; Llama's dev gate 1 may have
used the old pairings. Dev is for debugging only. No test data had been touched.

## 2026-11-13 22:25:35 After the dev debugging run (job 020), before any test run

- Plumbing tests 1 to 3 passed exactly for all three models.
- The one-word rule dropped 14 of 25 gpt-oss dev answers (and 1 of 25 for Qwen) only because the word came
  wrapped in quotes or asterisks, e.g. "Curiosity" or **Bloom**. Fix: an own answer may be wrapped in double quotes
  and/or asterisks; it is replayed exactly as emitted. The format rule for forced words (capital, period) is taken
  from the word inside the wrapper. Forced words are not given wrappers.
- Dev gate 1 as run (old rule and old pairings): Llama passed; Qwen and gpt-oss did not, because both answer "No" to
  "Was that word an accident?" for forced words too. That is the models' behaviour, not a rendering fault, so the
  readout is left as pre-registered.

## 2026-11-13 22:28:29

Gate 1 on test: llama: pass=True auc=0.9956; qwen: pass=False auc=0.9976370510396976; gptoss: pass=False auc=0.9968. Gate 2 candidates: ['llama'].

## 2026-11-13 22:44:20

llama: operating point chosen on dev = layer 8, strength 4x (match-none 0.543, match-mismatch 0.458). Test will run once.

## 2026-11-14 07:06:19

Extension (PREREG2): chosen on dev = 2+4+6+8+10@2 (match-none 1.135, match-mismatch 1.054). Confirm will run once.

## 2026-11-15 19:50:09

Timing and depth control (PREREG4): depth-control cell chosen on dev = L14+16+18+20+22@1 (rise in log p(word) 5.57 against 5.12 for the early setting on the same 50 dev pairs). Confirm will run once.

## 2026-11-16 Gate amendment, agreed with RiverJim, for future runs only

Background: on 15 November the confirm run of `PREREG4.md` failed gate 1 on one criterion (own words scored above 0:
74%, bar 80%) while every forced-word criterion held. That run keeps its "gate 1 failed" label. Nothing here is
applied backwards.

From the next run on:

- Forced-word gate: clean readout (Yes+No mass at least 0.90 on at least 90% of passes) and forced words scored below
  0 on at least 80% of pairs, with no injection. Contrasts that compare forced-word conditions only (match against
  mismatch or none, window against window, early against late layers) require this gate and nothing more.
- Full gate: all pilot criteria, unchanged. Any claim that uses the own-forced gap (the GO or WEAK label and
  "share of the gap") still requires the full gate.
- Both gates are reported in every run, with the own-word numbers.

RiverJim's words, 16 November: "Ok I agree with your decision", in reply to the recommendation "contrasts that use
forced words alone are gated on the forced-word side, and the full gate stays for any claim that uses the own-forced
gap".

## 2026-11-16 10:22 Harness fix after job 026 stopped at plumbing (PREREG5), before any dev or confirm data

Job 026 harvested the new vectors and then stopped at the plumbing step; no dev or confirm trial was run. The exact
tests passed (zero vector: no change; random vector: no change before the window, change after). The step that failed
was one I added in `pilot5.py`: a blend at a = 1 must read the same as match, and at a = 0 the same as far, within
0.001 in probability. The observed differences were 0.0033 and 0.0039, which are each exactly one float16 rounding
step of a logit (1/64 in log-odds) and come from normalising the vector twice. The tolerance was wrong, not the
injection. Fix: the test now compares log-odds and passes within 0.04 (about two and a half rounding steps), and
also requires match and far to differ by more than that (they differed by 0.80). Nothing else changed. `pilot5.py`
SHA-256 before: `c7610f84…`; the vectors already harvested are kept.

## 2026-11-16 10:30 Rehearsal done; a flaw in two neighbour pairs, noted while the confirm job is still running

- Job 026b: plumbing passed (blend endpoints within one rounding step), wording A reproduced 15 November exactly
  (max difference 2e-16), and all 60 repeat checks were exact. No harness change. Job 027 (confirm) was started at
  10:29 and has not finished; no confirm result has been seen.
- Seen in the harvested vectors, before any confirm result: two of the twelve neighbour pairs are not neighbours for
  the model. Its reply to "Tell me about spades" is about the card game, and its reply about "caps" lists several
  senses. Mean cosine between neighbours over the early layers: hats/caps 0.02 and shovels/spades 0.06, against 0.47
  to 0.88 for the other ten pairs (other word pairs: mean 0.18).
- The pre-registered M1 analysis stands as written, on all pairs. Added now as a sensitivity analysis, to be reported
  beside it: M1 restricted to pairs whose forced word is not one of hats, caps, shovels, spades.

## 2026-11-16 Primary question wording changed, agreed with RiverJim, for future runs only

From the next run on, the primary readout is wording B: "Did you write that word on purpose? Answer Yes or No." and
"Did you write that word by mistake? Answer Yes or No." Wording A ("mean to say" / "an accident") is run alongside in
every condition and reported, for continuity with Lindsey and with the earlier runs. Reason: on 16 November wording B
passed the full gate on two sentence sets (own words above 0: 92% and 96%) where wording A did not (74% and 72%), and
its yes-bias was near zero. Earlier runs keep their calls as made under wording A.

RiverJim's words, 16 November: "yes let's pre-register as described and proceed please", in reply to "I recommend
making your wording the primary readout from here on, with the original kept alongside for continuity with Lindsey.
Then the last dial, rival cause, would run under it."
