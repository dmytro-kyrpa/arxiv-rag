# Roadmap

Status of the arXiv-RAG build and what's next. v1 is functional, observable, and eval-backed.

## ✅ Done (v1)
- Ingest (500 arXiv abstracts) · embed (Voyage) · index (Chroma)
- RAG: grounded + cited answers + honest abstention (`NOT_IN_CORPUS`)
- Observability: Langfuse tracing (retrieve + generate spans; tokens/cost/latency)
- **Two-part eval** (reported separately):
  - Retrieval: context-recall / hit@k / MRR (deterministic)
  - Generation: faithfulness / correctness / citation-accuracy (LLM-judge) + abstention / over-abstention / format / latency (deterministic)
- Judge validation harness (cross-check agreement)
- Langfuse **Experiments** (dataset runs) — scores per item, aggregated per run, comparable across runs
- Versioning: config stamp (models, k, corpus, git SHA) + per-run result files
- Case study + teaching practical (packed into the AI-PM skill)

## 🔜 Next — ship v1
- [ ] **README** (CV/LinkedIn-grade). Must cover: the two-eval design; **observability incl. the
      instrumented, self-explaining LLM-judge** (judge is traced + returns a reason per verdict →
      the eval is auditable, not a black box); Langfuse Experiments as the results dashboard;
      honest tradeoffs + judge self-leniency caveat (never flex the 1.0s).
- [ ] Push to GitHub (personal project; cross-link the coding-agent repo)
- [ ] Grab a Langfuse Experiments screenshot (+ a judge-span screenshot) for the README

## 🔒 Integrity (do before presenting eval numbers as real)
- [x] **Verify the 25 golden questions** against source abstracts → 25/25 grounded (record: `data/golden_verification.md`); `verified: true` set
- [x] State the judge self-leniency caveat (same model family; corpus paper 2607.10626) — captured in `data/golden_verification.md` + `eval.py`
- [ ] Strengthen judge validation with **true-negative cases** (seed a few deliberately-unfaithful answers so the judge is tested on catching bad answers, not just passing good ones) — v2

## 🚀 v2 — the flagship improvement loop (best interview story)
- [ ] **Hybrid retrieval (BM25 + vector) + rerank** → targets the g20 miss (exact-term "AB-RAG" that vector-only missed)
- [ ] Re-run the experiment → **compare v1 vs v2 runs side-by-side in Langfuse** (show `retrieval_hit` improve)
- [ ] Full-text chunking (beyond abstracts) — retire the abstracts-only tradeoff

## 🧊 Deferred / optional
- [ ] Extra eval metrics: answer-completeness, token-cost per query, consistency (same Q twice)
- [ ] Push few-shot examples ONLY if a future eval shows format/abstention drift (eval-first)
- [ ] Retrieval-side abstention gate (distance threshold) as a cheap deterministic guard
- [ ] Langfuse prompt management (version prompts in the UI)

## Notes
- Corpus is recency-scoped (Apr–Jul 2026) → questions must be answerable from recent papers.
- The eval is the differentiator; keep it central in all framing (README, case study, LinkedIn).
