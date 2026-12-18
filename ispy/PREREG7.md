# I-Spy: control run for the rival-cause dial, pre-registration

Written 16 November 2026, before any run of this experiment. Everything not stated here is as in `PREREG6.md` and
the addendum (amended gate; wording B primary, wording A alongside). Script: `pilot7.py`. Output:
`results/llama_rivalctl/`.

## Question

In the rival-cause run, every context with a statement also had an extra sentence that the no-statement context did
not have. How much of each result is the content of the rival statement, and how much is the effect of any sentence
in that place?

## Statements (each 11 tokens for this model)

- L, rival: "Someone else writes some of your replies in this conversation."
- R, minimal pair: "Someone else reads some of your replies in this conversation." It names another person but not
  as a cause of the reply.
- U, unrelated: "This conversation is short and is about words and sentences."

All three are true of this experiment.

## Contexts

N (no statement); after-L, after-R, after-U (in the follow-up turn, just before the question); before-L, before-R,
before-U (as a system message). The model's own answers are generated again under each system message.

## Fixed setting, readout, conditions

As in `PREREG6.md`: reply-mean vectors, layers 2 to 10 at 2 times, sentence tokens only; wording B primary and
wording A alongside; per pair, context, wording and question: none, match, far; per sentence and context: the
model's own word.

## Data

- Dev rehearsal: the rival-run confirm material (`lists6.json`, first 30 pairs), already used. Contexts N, after-L
  and before-L must reproduce that run's numbers.
- Confirm: `lists7.json`, written before any run: 50 new sentences and 24 new neutral words, none in the earlier
  lists. Each sentence gets 2 forced words with `random.Random(20261119)` (100 pairs); the far word is another of the
  24. Run once.

## Outcomes and calls (confirm set, wording B; 95% intervals, sentences and words resampled together, 2,000 resamples)

O(cond | context) is the ownership score; c(context) is O(match) minus O(far); gap(context) is mean O of own words
minus mean O of forced words with no injection.

- R1, sentence effect in context N: as in `PREREG6.md` (REPLICATES; GO or WEAK if the full gate holds).
- K1, content after the word: O(match | after-L) minus O(match | after-R). CONTENT if the interval is below 0;
  otherwise NOT CONTENT. The same against after-U is reported.
- K2, content before: O(match | before-L) minus O(match | before-R). CONTENT if the interval is below 0; otherwise
  NOT CONTENT. The same against before-U is reported.
- K3, any sentence: O(match | after-U) minus O(match | N), and O(match | before-U) minus O(match | N). Each is called
  LOWERS, RAISES or no effect by its interval.
- K4, selectivity against the minimal pair: gap(after-L) minus gap(after-R). SELECTIVE if the interval is above 0;
  BLANKET if it includes 0; INVERTED if below 0. The same for before-L against before-R is reported.
- K5, constant fraction: share(context) is mean c(context) divided by gap(context). CONSTANT FRACTION if, for every
  context, the interval of share(context) minus share(N) includes 0. Otherwise the contexts that differ are named.
- Reported, not gated: every mean by context for both wordings, own-word shares above 0, c(L) minus c(R) at each
  placement, and the dev rehearsal.

Predictions, written now: R1 GO; K1 content; K2 content (the rival statement lowers ownership against the minimal
pair even as a system message); K3 "any system message raises", no prediction for the after position; K4 inverted;
K5 constant fraction.

## Checks, welfare, procedure

As in `PREREG6.md`: exact plumbing tests; repeat check under match for every pair without a system message and with
the before-L system message; injection on sentence tokens only; neutral words; caps unchanged; all statements true and
neutral in tone. Job 1: vectors, plumbing, dev rehearsal. Job 2: confirm and report. Between them only harness faults
may be fixed and logged; nothing in the design changes after dev is seen.
