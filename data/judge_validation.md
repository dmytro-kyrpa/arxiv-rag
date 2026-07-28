# Judge Validation Sheet

Read each ANSWER against its retrieved context. Is every claim supported? (faithful yes/no)

Put labels in `data/judge_labels.json` as `{"g05": true, ...}` then re-run for agreement.

## g21  (judge says faithful=True)
**Q:** What does QASC integrate into the chunking stage that fixed/semantic chunking doesn't?
**Retrieved:** ['2605.22834', '2606.00881', '2607.01852', '2606.16661', '2605.00318']
**Answer:**
QASC integrates **user queries** directly into the chunking stage, which fixed chunking and semantic chunking do not do [2605.22834]. Specifically, it uses cosine similarity scoring between sentence and query embeddings to identify seed sentences, contextual window expansion around those seeds to preserve coherence, and chunk-level score aggregation to ensure holistic relevance — all driven by the query at segmentation time [2605.22834].

Sources: [2605.22834]

**Your label (faithful yes/no):** ____

## g04  (judge says faithful=True)
**Q:** What problem does the RARE framework address in RAG evaluation?
**Retrieved:** ['2606.25191', '2607.14400', '2605.05818', '2605.08838', '2604.19047']
**Answer:**
The RARE framework addresses the mismatch between existing QA benchmarks and real-world RAG systems caused by **high document redundancy**. Standard benchmarks assume distinct documents with minimal overlap, but real-world corpora (e.g., financial reports, legal codes, patents) exhibit strong inter-document similarity. This mismatch undermines evaluation validity in two ways: (1) retrievers can be unfairly undervalued when they retrieve documents with sufficient evidence that aren't the exact expected ones, and (2) retrievers performing well on standard benchmarks often generalize poorly to highly redundant real-world corpora [2604.19047].

Additionally, RARE addresses the unreliability of LLM-based benchmark data generation, where LLMs often yield trivial outputs when multiple quality criteria are required. Its CRRF component scores criteria separately and fuses decisions by rank to improve reliability [2604.19047].

The framework demonstrates the severity of this gap: a strong retriever baseline drops from 66.4% PerfRecall@10 on standard 4-hop General-Wiki to only 5.0–27.9% PerfRecall@10 on domain-specific corpora, revealing robustness gaps that current benchmarks fail to capture [2604.19047].

Sources: [2604.19047]

**Your label (faithful yes/no):** ____

## g01  (judge says faithful=True)
**Q:** What advantage do hypergraph-based RAG systems have over traditional graph-based RAG?
**Retrieved:** ['2607.19830', '2606.07218', '2606.25656', '2605.19735', '2606.15971']
**Answer:**
Hypergraph-based RAG systems offer several advantages over traditional graph-based RAG:

1. **Richer relational structure**: Hypergraph-based RAG systems surpass traditional graph-based approaches by organizing complex **n-ary atomic facts** among entities, rather than relying solely on **binary relationships** [2607.19830].

2. **Better multi-hop evidence organization**: Traditional graph-based memories often rely on pairwise or entity-centered keys that **fragment multi-hop evidence**, whereas hypergraph key-value retrieval assembles answer-path hyperedges that expose answer chains more effectively. Weighted hypergraph key-value retrieval improves over KG-PPR by +3.426 F1 on 2WikiMultiHopQA and +3.592 F1 on MuSiQue [2606.07218].

3. **Reusable evidence-control mechanism**: Key-value-separated hypergraph organization can serve as a reusable evidence-control mechanism for multi-hop RAG, and source-level ablations show that matched non-hypergraph structured signals do not match the hypergraph key-value gains [2606.07218].

4. **Visual structure awareness** (unique to VizRAG): By incorporating visual representations of hypergraphs, hypergraph-based RAG can leverage the visual perception capabilities of modern multimodal LLMs, which unimodal text-centric graph RAG frameworks cannot [2607.19830].

Sources: [2607.19830], [2606.07218]

**Your label (faithful yes/no):** ____

## g24  (judge says faithful=True)
**Q:** What three ideas underpin the retrieval pipeline for the Ukrainian document-understanding task?
**Retrieved:** ['2605.10296', '2604.22095', '2605.20684', '2605.22203', '2605.03799']
**Answer:**
Based on [2605.10296], the retrieval pipeline for the Ukrainian multi-domain document understanding task is built around three ideas:

1. **Contextual chunking of PDFs** — preserving document structure during ingestion [2605.10296]
2. **Question-aware dense retrieval and reranking** — relevance estimation conditioned on both the question and answer options [2605.10296]
3. **Constrained answer generation from a small set of reranked passages** — limiting generation to top reranked passages rather than the full document [2605.10296]

Sources: [2605.10296]

**Your label (faithful yes/no):** ____

## g09  (judge says faithful=True)
**Q:** What mechanism does the QPP study propose to pick the best query variant before running the full pipeline?
**Retrieved:** ['2604.22661', '2607.04008', '2605.27220', '2607.16431', '2604.18257']
**Answer:**
The study proposes using **Query Performance Prediction (QPP)** as a mechanism for variant selection, specifically focusing on **intra-topic discrimination** — selecting the optimal reformulation among competing variants of the same information need, rather than estimating query difficulty across different topics [2604.22661].

Key findings include:
- Both **pre- and post-retrieval predictors** are evaluated under correlation- and decision-based metrics [2604.22661].
- Notably, **lightweight pre-retrieval predictors** frequently match or outperform more expensive post-retrieval methods, offering a latency-efficient approach to robust RAG [2604.22661].
- The approach enables **selective execution**: identifying the best query variant *before* incurring downstream retrieval and generation costs [2604.22661].

Sources: [2604.22661]

**Your label (faithful yes/no):** ____
