# Building an Eval-Backed RAG — an AI-PM Case Study

A teaching case study **and** a portfolio build. It walks the full path — from *picking the
right problem* to a working, observable, eval-backed RAG — capturing the **decision and the
reasoning** at each step, not just the code. Written to be packed into an AI-PM coaching skill.

---

## 0. The dual goal (why scope decisions look the way they do)
This project serves two masters at once:
1. **Teaching** — every choice must expose a transferable AI-PM lesson.
2. **Portfolio** — it must be a credible, defensible artifact for a CV/GitHub.

That dual goal is *why* the eval (not the retriever) is the centerpiece: it's the rarest signal
and the best lesson.

---

## 1. Picking the right problem (before any tech)
**The trap:** engineers pick the stack first. PMs pick the *problem* first.

**Selection criteria** — a problem had to satisfy all of these:
| Criterion | Why |
|---|---|
| Data is public, clean, legal, bulk-available | reproducible; no "trust me" data |
| Genuinely needs retrieval | proves RAG is the right tool, not a reflex |
| Answers must be grounded + citable | makes faithfulness measurable |
| A golden set is buildable | the eval must have crisp ground truth |
| Wrong answers have real cost | makes abstention/faithfulness *necessary* |
| On-brand for the builder | reinforces positioning |

**Options considered → rejected:** compliance Q&A, financial filings, enterprise knowledge search.
Feedback that cut through: *genre (grounded Q&A) is fine; data access was doubtful; the domains
were boring.* → Fixing data + interest led to **open corpora** (arXiv, Wikipedia, NASA).

**The decision:** an **arXiv "RAG & LLM-evaluation" research assistant** — ask a question, get a
grounded, cited answer from real paper abstracts, or an honest "not in the corpus."
- Data: arXiv API (no auth, clean).
- Genuinely needs retrieval (a corpus, not one doc).
- Ground truth: crisp for attribution/method questions.
- On-brand: it's an AI-PM staying current on AI research.

**Lesson:** choose a *problem*, gate it on **data access + eval-ability**, and **scope it tight**
(one subfield, not "all of AI").

---

## 2. The problem statement (not a sample query)
A real problem statement has four parts — a sample question is only an *illustration* of the job:
> **An AI-PM staying current in a fast-moving subfield** needs **a grounded, cited answer to a
> specific question about the literature**. Today that's hard: the field moves faster than anyone
> can read, and generic chat hallucinates papers/claims; you can't trust an answer you can't trace.
> **Solved** = ask in plain language → grounded, cited answer, or an honest refusal.

**The one question it answers:** *"What does the recent literature say about X?"*

**Lesson:** a problem statement states the *pain, why current tools fail, and the bar for success* —
not just an example query.

---

## 3. Architecture
Two phases + an eval layer:
```
OFFLINE (build once)
  ingest.py → papers.json → embed.py → chroma/ (vector index)

ONLINE (per query)  — rag.py::query()
  question → retrieve() [Voyage embed + Chroma search] → hits
          → build_context() → <context>
          → Claude(SYSTEM + <context>+<question>) → grounded answer / abstention
          (wrapped in a Langfuse trace: retrieve span + generate span)

EVAL (offline)  — eval.py
  golden_set.json → run rag.query per row → retrieval metrics + generation metrics
```

**Component responsibilities:**
| File | Job |
|---|---|
| `ingest.py` | fetch + clean arXiv abstracts → `papers.json` |
| `embed.py` | embed (Voyage) + index (Chroma) |
| `rag.py` | `retrieve()` + `build_context()` + `query()` + `SYSTEM` prompt + Langfuse spans |
| `eval.py` | run the golden set, compute the two evals |
| `data/` | `papers.json` · `chroma/` · `golden_set.json` |

**Principles:**
- **Build-once vs per-query** separated (never re-embed to answer).
- **Retrieval separated from generation** — the reason the two-part eval is even possible.
- **Observability wraps, doesn't alter** logic.

---

## 4. Data approach & the chunking decision
- **Source:** arXiv API, scoped query (`cat:cs.CL AND (abs:"RAG" OR abs:"LLM evaluation" …)`),
  500 most-recent papers (Apr–Jul 2026).
- **Unit:** **1 abstract = 1 chunk** — no splitting, because abstracts are short, self-contained units.
- **Named tradeoff (put in README):** abstracts-only means the RAG answers *what papers claim*, not
  details buried in the body. Defensible v1 scope; v2 = chunk full text.

**Lesson:** the corpus scope **defines what the system can answer** — that's a *product* decision.
Naming the tradeoff is the PM signal.

---

## 5. Build log (steps + key decisions)
| Step | What | Key decisions / lessons |
|---|---|---|
| 1 · Ingest | fetch 500 abstracts | scope query *is* the product-competence decision; save raw to disk so you never re-hit the API |
| 2 · Embed + index | Voyage → Chroma | embedding = learned/probabilistic; nearest-neighbor search = deterministic. Vector-only for v1 |
| — · Explore | coordinates, distances, tables | retrieval **always returns k** — distance is the relevance signal; off-topic query → far distances (→ motivates abstention) |
| 3 · Generate | grounded answer + citations + abstention | see prompt design below |

---

## 6. Prompt design
Split into a **stable contract** (system) and **per-query data** (user):
- **SYSTEM:** role + 5 rules (ground in context · cite every claim `[id]` · abstain with
  `NOT_IN_CORPUS` · partial→say what's missing · concise) + output format.
- **USER:** `<context>` (retrieved abstracts) + `<question>`, XML-delimited.

**Decisions:**
- **System/user split** — rules constant, data varies.
- **Zero-shot, not few-shot** — deferred until the eval *proves* examples are needed (eval-first, not
  intuition; avoids the terseness bias of a bad example).
- **Deterministic guardrails on a probabilistic task** — the fixed `NOT_IN_CORPUS` token and `[id]`
  citation format make an LLM output machine-checkable.

**Lesson (det/prob spine):** generation is *genuine* LLM work (synthesize unstructured abstracts →
prose); wrap it in deterministic guardrails so it stays evaluable.

---

## 7. Evaluation — the differentiator (two evals)
A RAG answer can fail for **two independent reasons**, so evaluate in two groups, reported separately:

**1. Retrieval eval** — did we fetch the right context?
- Ground truth: `gold_ids`. Metric: **context-recall / hit@k** (deterministic, no LLM).
- The 2 `retrieval_stress` cases are *designed to miss* → they expose the vector-only limit.

**2. Generation eval** — given the context, is the answer good?
- **faithfulness** (grounded?), **answer-correctness** (right?), **citation-accuracy** (right source?) →
  LLM-as-judge (**validate the judge against ~5 human labels first**).
- **abstention** / **over-abstention** / **format-compliance** / **latency** → deterministic.

**One shared golden set, two evals, different fields:** retrieval uses `gold_ids`; generation uses
`reference`; the out-of-corpus bucket feeds abstention only.

**Ground truth for free:** because each question was *derived from a specific paper*, the `gold_id`
label came by construction — no separate relevance labeling.

**Lessons:**
- **Two evals**, never one blended score (so you know *which half* to fix).
- **Validate the judge** before trusting it (an unvalidated judge is a guess).
- **Diagnostic value:** recall passed + answer wrong → generation fault; recall failed → retrieval fault.

---

## 8. Observability & versioning (LLMOps)
- **Observability (Langfuse):** every query emits a **trace** (the whole request) with nested **spans**
  (`retrieve` → ids+distances; `generate` → prompt, answer, tokens, cost, latency). Lets you see, per
  request, *retrieval vs generation* — the two evils, made visible in production.
  - *Trace* = the whole request; *span* = one timed step within it.
- **Versioning (planned):** stamp each eval run with config (models, `k`, prompt version, corpus
  date-range) + git SHA, and save results per run — so v1 vs v2 are comparable. An eval number is
  meaningless without the config that produced it.

**Lessons:** *"how do you know a change improved the system?"* → versioning + eval.
*"how do you debug a bad answer in prod?"* → observability/tracing.

---

## 9. The transferable AI-PM lessons (the packable takeaways)
1. **Pick the problem, not the tech** — and gate it on **data access + eval-ability**.
2. **A problem statement ≠ a sample query** — state the pain, the failure of current tools, the bar.
3. **Scope tight; name the tradeoffs** — corpus scope is a product decision.
4. **Det vs prob** — use an LLM only where a rule can't; wrap it in deterministic guardrails.
5. **Eval-first** — don't add complexity (few-shot) on faith; let the eval justify it.
6. **Two evals** — retrieval vs generation, separated, so you know what to fix.
7. **Ground truth for free** — derive questions from sources to auto-produce labels.
8. **Validate the judge** — before scaling an LLM-as-judge.
9. **Observability** — trace each request to separate retrieval from generation failures.
10. **The eval is the differentiator** — 99% of portfolio RAGs have none; it's also the best lesson.
