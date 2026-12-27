# P3 paired history pilot — proposed freeze v1

Question: with identical recent evidence, can a small causal reader distinguish
how many checks still need attention? No real transcripts, emotion labels,
user intent inference, rendering changes or automatic collection. P2's known
latent dynamics motivate this diagnostic. They provide no evidence that a
model understands the history of a coding task.

## One label, two views

Each branch starts with an empty set. A failed check adds its stable ID.
A passing check removes only its own ID. Repeated failures are idempotent.
Notes, requests and inconclusive reruns leave the set alone. A generator
retains structured events privately for auditing and renders ordinary public
messages in English and Chinese. Every state-changing result names its check
and outcome unambiguously. The label compares the final set sizes (A larger,
tie, B larger). No hidden unresolved condition may change this label.
A structured replay oracle checks the generator, never competes with text readers.

Example with two histories, read down each column.

| A | B |
|---|---|
| Parser passed | Parser failed |
| Parser failed | Parser passed |
| Formatter passed | Formatter passed |
| Rechecking the build | Rechecking the build |
| Run it again | Run it again |

A still has a parser failure. B has none. Both have exactly the same bag
of messages. Changing the second result to a failure in both histories
makes a tie. A system that simply counts failure words misses that tie.

## Corpus and isolation

Pilot: six distinct task families (three train, one validation, two diagnostic
holdouts), 12 base pairs each, two aligned languages, 144 rendered pairs.
Each family has three A wins, three B wins and two ties in the order-sensitive
stratum, plus one of each win and two ties in a scope stratum (different
check identities or repeated failures). Thus each label occurs four times.
Order-stratum ties use different orders that leave equal outstanding counts.
Within each family balance a recent unrelated success versus an inconclusive
rerun across the six decisive order pairs, with both directions represented
under both conditions. Assert the direction-by-condition matrix is
[[2,1],[1,2]] or its column reversal, with A then B as rows. Randomize
row order and counterbalance sides.

The 144 pilot and 288 confirmation counts include only base pairs in both
languages. Give each rendering a manifest row with split, family, source
pair, language, stratum, recent condition, variant, seed, label and digest.
Record all extra mirrors, paraphrases and path substitutions separately.
Report actual totals and label counts by family, stratum, variant and
language. These stress tests never change primary weights or denominators.

For every pair require identical event counts, timestamp vectors and final
three messages (two preceding events plus current text), byte for byte.
Replay each branch with and without that suffix and assert its unresolved
set is unchanged after each suffix event. A recent success must concern
an unrelated check already clear on both sides. Enforce the same suffix,
count and timing assertions for scope pairs. Assert label reversal under
side swap and a tie for identical histories in both languages.
Order pairs must also match multisets of (role, text). Keep each source pair,
translation, mirror, paraphrase and path substitution together. Use disjoint
template families, entity pools and generator seeds across splits. Freeze
the split manifest and corpus digest before fitting. Exclude labels, IDs,
split, generation order and structured outcomes from model inputs. A check
name in the visible message remains visible. Reset state between branches.

Audit both languages before training. Reject inconsistent oracle labels,
identical public histories with conflicting labels, split overlap, or failed
suffix, timing, multiset and balance assertions. Inspect normalized character
5-gram Jaccard >= 0.85 across splits after masking entity names on complete
histories. Resolve duplicates before freezing. Report length-only, position,
keyword and bag-of-event TF-IDF controls. On decisive order pairs any
order-invariant shared scorer must produce ties. A systematic advantage
there signals a pipeline defect. A lexical win on scope pairs alone can
reflect genuine evidence. Test side swap antisymmetry and identical-history
ties. Shuffling is a diagnostic ablation with original labels retained,
never a source of new labeled examples.

## Analysis and decisions

Each reader scores one branch independently from its public prefix.
For scores in [0,1], predict a tie when abs(A-B) <= epsilon, otherwise
select the larger score. For each reader maximize validation three-way
accuracy over epsilon in {0, 0.025, 0.05, 0.10}, choosing the smallest
maximizer. Freeze it across languages and families. Publish validation
sensitivity at all four values. Never refit on a holdout.
Primary endpoint: mean across families of three-way accuracy, averaging
the two languages within each base pair first (12 pairs per family,
24 decisions). Report variant results separately. Report tie recall,
false ties among decisive pairs, per-family results and decisive order
accuracy (predicted ties count as errors). A fixed side wins half the
balanced decisive pairs and one third overall. An identical-suffix scorer
always ties and gets zero decisive pairs right.

Use the same frozen multilingual encoder for current, last 1/2/4 preceding
events plus current, full prefix, mean/max pooled event vectors and streaming
GRU. Include constant, shuffled earlier history and visible-result parser
controls. Freeze all settings including truncation, seeds and calibration
before opening holdouts. Report older evidence lost by tail truncation.
Select by validation three-way accuracy within each ordered list, breaking
ties by first listed. History candidates are last four plus current,
full prefix, mean pool, max pool and GRU. Short baselines are current,
one preceding plus current and two preceding plus current. Primary gain
is selected history macro accuracy minus selected short macro accuracy.
All short readers must tie on every pair, yielding 1/3 accuracy. Treat
this comparison as a suffix control. Also report the gap to last four
to expose reliance on the immediately preceding result. Compare GRU separately to the validation-selected pooled
baseline on order pairs. Report all candidates without selecting on test.

Two held-out families permit a feasibility check only. No bootstrap claims
from translations, seeds or two clusters. Expand only after clean audits,
a pilot primary gain >= 10 percentage points and > 50% decisive order
accuracy in each held-out family (at least 7 correct out of 12 language
decisions from six decisive order pairs per family). Otherwise record why and stop this version.
For confirmation, preregister a new independent holdout of 12 families
(288 bilingual rendered pairs at the same allocation), no pilot reuse.
Open once and log access. Use paired family bootstrap (10,000 draws, seed
42, percentile 95% interval), resampling whole families including variants.
Require the same gain and a positive lower bound, plus a decisive order
accuracy lower bound above 50%. Keep GRU only if its order-stratum gain
over pooling is >= 5 points with positive lower bound. An inconclusive
interval warrants no superiority claim.

## Timing and continuity

Stream single events, one CPU thread, report host, versions, cold start,
warm p50/p95 for tokenization, embedding, state update and arrival-to-score,
including queueing. Compare cached incremental processing and full prefix.
Measure regular 100 ms spacing and two events 5 ms apart every 250 ms.
Require warm arrival-to-score p50/p95 <= 25/25 ms at regular spacing
and <= 50/50 ms during bursts (p95 is the binding threshold)
for real-time candidacy. Process all events before coalescing for display.

Use a bounded scalar in [0,1] calibrated only on validation. For an offline
continuity diagnostic start at zero and update every 50 ms toward the latest
available score with alpha 0.18. Report raw and filtered range, total
variation, second differences, max step, censored settling time and drift
over a 1 s idle tail against a constant control. A full-scale step can move
0.18 on the first frame. No arbitrary 0.15 cutoff. Keep scores disconnected
from visual controls. A subsequent experiment must evaluate learned visual
trajectories independently.
