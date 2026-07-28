# Grounded RAG over AI research — with the evaluation and observability to trust it

I wanted a way to keep up with a fast-moving corner of AI — the flood of new papers on **RAG and LLM
evaluation** — without reading all of them, and without trusting a chatbot that invents citations. So I
built a small research assistant: ask it a question, and it answers **grounded in real arXiv papers, with
citations** — or it tells you honestly when the answer isn't in its library.

Answering, it turns out, is the easy part. The question that actually matters for any AI product is:
**how do you know the answer is any good — and how do you find out when it isn't?** That's what this
project is really about. It's a working RAG wrapped in the two things most demos skip: a real
**evaluation** and full **observability**.

*Companion to my [self-correcting coding agent](https://github.com/dmytro-kyrpa/langgraph-coding-agent):
that project pairs an **agent** with a **benchmark**; this one pairs a **RAG** with an **eval**.*

---

## What it does

Ask something like *"How can retrieval precision in RAG be improved?"* and the assistant:

1. finds the most relevant paper abstracts (Voyage embeddings + a Chroma vector index),
2. hands them to Claude with one rule — **answer only from these papers, and cite every claim by its arXiv id**,
3. returns a grounded, cited answer — or, when the retrieved papers don't cover the question, it
   **refuses** (`NOT_IN_CORPUS`) instead of making something up.

That refusal is deliberate. A RAG that always answers — even with no supporting evidence — is a confident
liar. Knowing when to say *"I don't know"* is a feature, and the evaluation later checks it explicitly.

**Source of truth.** The assistant only ever answers from a fixed corpus of **~500 recent arXiv abstracts
(Apr–Jul 2026) on RAG & LLM evaluation**, pulled from the arXiv API. That boundary is the point: it's why
every claim can be cited to a specific paper, and why the system can honestly refuse anything that falls
outside it. *(v1 indexes abstracts, not full paper bodies — a deliberate scope, see limitations.)*

---

## Architecture & design

The system has three moving parts — build the index once, answer questions online, and evaluate the whole
thing offline:

```
 ┌── OFFLINE · build the index (once) ─────────────────────────────────────────┐
 │   arXiv API ──▶ ingest.py ──▶ papers.json ──▶ embed.py (Voyage) ──▶ Chroma   │
 └─────────────────────────────────────────────────────────────────────────────┘
                                         │
 ┌── ONLINE · answer a question (rag.py) ▼──────────────────────────────────────┐
 │   question ──▶ retrieve (Voyage embed + Chroma top-k) ──▶ [context]           │
 │                       │                                                       │
 │                       ▼  grounded prompt: "answer only from context, cite     │
 │                          [arXiv id], else abstain"                            │
 │                    Claude ──▶ grounded, cited answer   |   NOT_IN_CORPUS       │
 │   (whole request wrapped in a Langfuse trace: retrieve span + generate span)  │
 └───────────────────────────────────────────────────────────────────────────────┘
                                         │
 ┌── EVAL · grade it (eval.py / experiment.py) ▼────────────────────────────────┐
 │   golden set ──▶ run RAG per question ──▶  ├─ retrieval eval  (recall/hit@k)  │
 │                                            └─ generation eval (judge + rules) │
 │                          ──▶ Langfuse Experiment: scores per run, comparable  │
 └───────────────────────────────────────────────────────────────────────────────┘
```

Two design decisions carry the whole project:

- **Retrieval and generation are separate stages.** That's what makes the two-part eval possible — you
  can test each independently and know *which* one failed.
- **Generation is genuine LLM work wrapped in deterministic guardrails.** Synthesising abstracts into
  grounded prose is real LLM territory, but a fixed `NOT_IN_CORPUS` token and a strict `[arXiv id]`
  citation format keep the probabilistic output **machine-checkable**.

---

## The core idea: a RAG can fail two ways, so it needs two evals

When a RAG gives a bad answer, there are two very different culprits, and a single "accuracy" score hides
which one it was:

- **Retrieval failed** — it never fetched the right paper, so the answer was doomed before the model
  wrote a word.
- **Generation failed** — the right paper *was* retrieved, but the model misused it, added outside facts,
  or cited the wrong source.

So I grade them **separately**. Retrieval is deterministic (did the correct paper land in the top-k? →
context-recall, hit@k, MRR — no LLM needed). Generation is judged on faithfulness, correctness, and
citation accuracy — plus deterministic checks for abstention, format, and latency. The ground truth is a
**30-question golden set** I built by deriving each question *from* a specific paper, so the "correct
source" label came for free, by construction.

![Langfuse Experiments — three eval runs compared, with cost/latency charts and per-run score averages (context-recall 0.96, generation scores 1.0)](docs/img/experiments-runs.png)

---

## The most instructive thing that happened

The eval caught a real failure — and it turned out to be the best part of the project.

One question asked what limitation a paper called **AB-RAG** addresses. Vector search **missed it
entirely** — the paper wasn't even in the top 20. Why? The question was phrased abstractly, which doesn't
sit near the paper's content in embedding space, and "AB-RAG" is an **exact keyword vector search can't
match** (a keyword/BM25 search would have found it instantly).

The satisfying part: because retrieval handed the model irrelevant papers, the RAG **correctly refused to
answer** rather than hallucinate. The failure propagated *correctly* — retrieval broke, generation stayed
honest. That single case shows both evals at once, and it wrote the argument for the next version (hybrid
keyword + vector retrieval) all by itself.

![g20 — the eval caught a real retrieval miss; the RAG correctly abstained instead of hallucinating (retrieval_hit = 0, did_not_over_abstain = 0)](docs/img/g20-abstention.png)

---

## Seeing inside it — observability

Every question is a **Langfuse trace**: open any query and see exactly what was retrieved (and how close
each match was) next to what was generated — so debugging a bad answer starts by asking *which of the two
evals failed*. Every eval run is a **Langfuse Experiment**, one row with all its scores, so successive
versions sit side-by-side and improvements are *shown*, not claimed.

I held the evaluator to the same standard. The LLM-as-judge is **not a black box**: its call is traced,
and it returns a **one-line reason for every verdict**, stored alongside the score. So for any answer you
can read *why* it scored the way it did — and audit the judge, not just believe it.

![A faithfulness score showing the judge's one-line reason — the judge is auditable, not a black box](docs/img/judge-reason.png)

---

## Results — read honestly

Two evals, reported separately (never one blended number):

| Retrieval | | Generation | |
|---|---|---|---|
| context-recall@5 | **0.96** | faithfulness | 1.0\* |
| MRR | 0.91 | answer-correctness | 1.0\* |
| | | citation-accuracy | 1.0\* |
| | | abstention (out-of-corpus) | 5/5 |
| | | latency (mean / p95) | 4.5s / 7.6s |

**\*** I don't present those 1.0s as a trophy. The generation judge is the *same model family* as the
generator (a known **self-leniency** risk), and it was validated only against *faithful* answers — so it
confirms the judge doesn't over-flag good answers, **not** that it catches every hallucination. What I
actually stand behind is the honest process — validating the judge, naming the caveat, and catching a real
miss — not the perfect scores. (Details: [`data/golden_verification.md`](data/golden_verification.md).)

---

## What this demonstrates (the one lesson)

If there's a single takeaway: **a relevant passage is not a correct answer, and a 1.0 from an unvalidated
judge is not trust.** Everything here follows from taking that seriously — separating retrieval from
generation so you know what to fix, guarding a probabilistic model with deterministic rules so its output
stays checkable, adding complexity (like few-shot examples) *only* when the eval proves it's needed, and
naming every tradeoff instead of hiding it. The reasoning behind each decision is in
[`CASE_STUDY.md`](CASE_STUDY.md).

---

## Stack

| Layer | Choice |
|---|---|
| Embeddings | **Voyage** (`voyage-3`) |
| Vector store | **Chroma** (local, persisted) |
| Generation + judge | **Claude** (Sonnet) |
| Observability + eval runs | **Langfuse** (traces + experiments) |
| Data | **arXiv API** (~500 recent RAG / LLM-eval abstracts) |
| Language | Python |

## Setup

You'll need three API keys — each has a free tier that comfortably covers this project:

| Service | What it's for | Get a key | Cost to run this |
|---|---|---|---|
| **Voyage** | embeddings | [voyageai.com](https://www.voyageai.com) | free (200M free tokens; this uses ~130K) |
| **Anthropic** | Claude generation + judge | [console.anthropic.com](https://console.anthropic.com) | pay-as-you-go, **~$0.40 per full eval run** |
| **Langfuse** | tracing + eval dashboard | [cloud.langfuse.com](https://cloud.langfuse.com) | free tier |

*(Anthropic's API is separate from a Claude subscription — you add a small amount of pay-as-you-go
credit. The entire build + a full eval run costs well under a dollar.)*

## Run it
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install arxiv voyageai chromadb anthropic langfuse python-dotenv
cp .env.example .env          # paste your Voyage / Anthropic / Langfuse keys

python3 ingest.py             # fetch ~500 arXiv abstracts
python3 embed.py              # embed + index into Chroma
python3 rag.py "How can retrieval precision in RAG be improved?"
python3 experiment.py         # run the eval as a Langfuse experiment
```

---

## Next steps

The `g20` miss already pointed the way. In priority order (full list in [`ROADMAP.md`](ROADMAP.md)):

- **Hybrid retrieval (BM25 + vector) + rerank** — the flagship next step. Fixes the exact-keyword miss,
  then I re-run the eval and **compare v1 vs v2 side-by-side in Langfuse** to show the recall improve.
- **Full-text chunking** — index paper bodies, not just abstracts, so the RAG can answer detail-level
  questions (retires the abstracts-only limit below).
- **A tougher judge validation** — seed deliberately-wrong answers as true-negatives, so the judge is
  tested on *catching* bad answers, not just passing good ones.

**Honest limitations (v1):** abstracts-only · vector-only retrieval · recency-scoped corpus (Apr–Jul 2026)
· same-family judge validated only on faithful answers. Each is a deliberate v1 scope with a fix above.

---

*Built by Dmytro Kyrpa — AI-native Product Manager. Companion project: [self-correcting coding agent](https://github.com/dmytro-kyrpa/langgraph-coding-agent).*
