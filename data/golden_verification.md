# Golden Set — Verification Record

**Verified: 2026-07-28. Result: 25/25 reference answers accurately grounded in their source abstracts.**

Method: each reference answer was cross-checked against the *full* abstract of its `gold_id`
(not just the retrieved snippet). Most references are near-verbatim from the abstract; several
(e.g. g19) are word-for-word.

## Notes / edge cases
- **g13** — the phrase "computational cost and limitations" comes from the paper's **title**
  (the corpus stores `title + abstract` as one unit, so this is still grounded in the indexed
  document). The abstract *body* emphasizes "challenges/overlooked issues." Accurate; flagged for
  transparency.

## Honesty caveats that travel with the eval numbers
- **Judge self-leniency:** the generation-eval judge is the **same model family** as the generator
  (Sonnet judging Sonnet), a known self-leniency risk (see corpus paper `2607.10626`, Eval-Pair
  Matrix). Judge-vs-cross-check agreement was 5/5, but the validation set contained only *faithful*
  answers — it confirms the judge doesn't over-flag, **not** that it catches unfaithful answers.
  A stronger validation (v2) seeds deliberately-unfaithful answers as true negatives.
- **Verification provenance:** this pass is a careful cross-check against source abstracts; a second
  independent human review is still worthwhile before quoting numbers in high-stakes settings.
