# Eval Plan — two separate evals

A RAG answer can fail for two independent reasons, so we evaluate in two groups
and report them SEPARATELY (never one blended score):

1. Retrieval eval  — did we fetch the right context?   [LOCKED below]
2. Generation eval — given the context, is the answer good?  [TODO — design later]

Diagnostic value of splitting them:
- context recall passed but answer wrong  -> GENERATION problem
- context recall failed                   -> RETRIEVAL problem (answer was doomed)

---

## 1. RETRIEVAL EVAL  — LOCKED

**Question it answers:** for each golden question, did `retrieve(q, k)` pull the
correct paper(s) into the top-k?

**Ground truth:** `gold_ids` in the golden set (the 25 answerable questions).
(Out-of-corpus / abstention cases have no gold_id -> excluded from retrieval eval.)

**Metrics:**
- context-recall / hit@k = fraction of golden questions where at least one
  `gold_id` appears in the retrieved top-k ids.  (primary)
- optional: precision@k, MRR (rank of the first gold hit) — nice-to-have.

**How computed (deterministic, no LLM, cheap):**
  for each golden row (answerable):
      hits = retrieve(q, k=5)            # rag.retrieve
      recall_hit = any(g in hits.ids for g in row.gold_ids)
  context_recall = mean(recall_hit over all rows)
  also break down by `type` (attribution / method / synthesis / retrieval_stress)

**Expectation:** attribution/method should score high; the two `retrieval_stress`
cases (#12, #22) are DESIGNED to miss -> they expose the vector-only limit and
motivate v2 (hybrid + rerank). A failing stress case is a success for the eval.

**Status:** design locked. Implement in `eval.py` when we return to Step 6.

---

## 2. GENERATION EVAL — LOCKED

**Question it answers:** given whatever context was retrieved, is the answer good?
Grade the ANSWER, not the retrieval.

**Metrics (v1):**

Semantic — LLM-as-judge (MUST validate the judge first, see below):
- faithfulness      = is every claim supported by the retrieved context? (0/1)
                      ground truth = the retrieved context itself
- answer-correctness = does the answer match the golden `reference`? (0/1)
                      ground truth = golden `reference`
- citation-accuracy = does each cited [arXiv id] actually support its claim? (0/1)
                      (distinct from faithfulness: checks the id->claim mapping)

Deterministic — plain code, no LLM:
- abstention        = on OUT-OF-CORPUS questions, did it output NOT_IN_CORPUS? (0/1)
- over-abstention   = on ANSWERABLE questions, did it WRONGLY refuse? (0/1) [false refusal]
- format-compliance = Sources line present + citations bracketed? (0/1)
- latency           = wall-clock seconds per query (mean + p95)   [added to v1]

**Judge validation (prerequisite, non-negotiable):**
hand-label ~5 answers for faithfulness -> compare to the LLM-judge on those 5 ->
report agreement %. Trust the judge only if it matches; else fix the judge prompt first.

**Reporting:** all metrics reported SEPARATELY (never blended), broken down by
question `type`. Latency reported as mean + p95.

**Dependency:** abstention + over-abstention need a small OUT-OF-CORPUS bucket
(~5 questions, expected output = NOT_IN_CORPUS). Not yet in the golden set — add it.

**Deferred to v2:** answer-completeness, token-cost per query, consistency
(same Q twice -> same answer?).

**Status:** design locked. Implement in `eval.py` when we return to Step 6.
