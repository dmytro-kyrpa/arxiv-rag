import sys, time, pathlib, voyageai, chromadb, anthropic
from dotenv import load_dotenv
from langfuse import get_client

load_dotenv(pathlib.Path(__file__).parent / ".env")

VOYAGE_MODEL = "voyage-3"
CLAUDE_MODEL = "claude-sonnet-4-6"
K = 5

SYSTEM = """You are a research assistant that answers questions about recent RAG and
LLM-evaluation papers, using ONLY the abstracts provided in <context>.

Rules - follow exactly:
1. Ground every statement in <context>. Use no knowledge beyond it.
2. After each claim, cite its source by arXiv id in brackets, e.g. [2607.19830].
   A claim with no citation is not allowed.
3. If <context> does not contain enough to answer, output ONLY this line,
   nothing else (no answer, no Sources line):
   NOT_IN_CORPUS: the retrieved papers don't cover this.
   Do not guess or use outside knowledge to fill the gap.
4. If <context> only partially answers, answer what is supported, then state
   explicitly what is missing.
5. Be concise and factual. No opinions, no background, no claims absent from <context>.

Output format when you can answer:
  <short grounded answer with inline [arXiv id] citations>
  Sources: [id], [id], ..."""

vo = voyageai.Client()
col = chromadb.PersistentClient("data/chroma").get_collection("arxiv_rag")
claude = anthropic.Anthropic()
lf = get_client()


def retrieve(question, k=K):
    qe = vo.embed([question], model=VOYAGE_MODEL, input_type="query").embeddings[0]
    res = col.query(query_embeddings=[qe], n_results=k,
                    include=["documents", "metadatas", "distances"])
    return [
        {"id": i, "title": m["title"], "text": d, "dist": dist}
        for i, m, d, dist in zip(res["ids"][0], res["metadatas"][0],
                                 res["documents"][0], res["distances"][0])
    ]


def build_context(hits):
    return "\n".join(f"[{h['id']}] {h['text']}" for h in hits)


def query(question, k=K):
    with lf.start_as_current_observation(name="rag-query", as_type="span",
                                         input={"question": question}) as root:
        # --- retrieve span ---
        with lf.start_as_current_observation(name="retrieve", as_type="retriever",
                                             input={"question": question, "k": k}) as rspan:
            hits = retrieve(question, k)
            rspan.update(output={"ids": [h["id"] for h in hits],
                                 "distances": [round(h["dist"], 3) for h in hits]})

        user = f"<context>\n{build_context(hits)}\n</context>\n<question>{question}</question>"

        # --- generate span (LLM call: model, prompt, answer, tokens, cost, latency) ---
        with lf.start_as_current_observation(
                name="generate", as_type="generation", model=CLAUDE_MODEL,
                input=[{"role": "system", "content": SYSTEM},
                       {"role": "user", "content": user}]) as gen:
            t0 = time.time()
            msg = claude.messages.create(
                model=CLAUDE_MODEL, max_tokens=500, system=SYSTEM,
                messages=[{"role": "user", "content": user}],
            )
            answer = msg.content[0].text.strip()
            gen.update(output=answer,
                       usage_details={"input": msg.usage.input_tokens,
                                      "output": msg.usage.output_tokens},
                       metadata={"latency_s": round(time.time() - t0, 2)})

        root.update(output={"answer": answer})
        return answer, hits


if __name__ == "__main__":
    q = " ".join(sys.argv[1:]) or "How can retrieval precision in RAG be improved?"
    answer, hits = query(q)
    print(f"QUESTION: {q}\n")
    print("RETRIEVED:")
    for h in hits:
        print(f"  [{h['id']}] dist={h['dist']:.3f}  {h['title'][:65]}")
    print("\nANSWER:\n" + answer)
    lf.flush()  # ensure the trace is sent before the script exits
