import pathlib, voyageai, chromadb
from dotenv import load_dotenv

load_dotenv(pathlib.Path(__file__).parent / ".env")
vo = voyageai.Client()
col = chromadb.PersistentClient("data/chroma").get_collection("arxiv_rag")

QUERIES = [
    "graph-based retrieval augmented generation",
    "evaluation metrics for retrieval quality",
    "using LLMs as judges to evaluate generated answers",
    "reducing hallucination in RAG",
    "multi-agent RAG systems",
]
N = 8   # dims to show
K = 3   # retrieved chunks per query

for qi, q in enumerate(QUERIES, 1):
    qe = vo.embed([q], model="voyage-3", input_type="query").embeddings[0]
    res = col.query(query_embeddings=[qe], n_results=K,
                    include=["metadatas", "distances", "embeddings"])
    ids, metas, dists, embs = (res["ids"][0], res["metadatas"][0],
                               res["distances"][0], res["embeddings"][0])

    print(f"\n### Example {qi}: \"{q}\"\n")
    # 1) which chunks were retrieved (titles first)
    print("**Retrieved chunks (title + total distance over all 1024 dims):**\n")
    print("| col | arXiv id | title | distance |")
    print("|--|--|--|--:|")
    for k in range(K):
        print(f"| P{k+1} | {ids[k]} | {metas[k]['title'][:60]} | {dists[k]:.3f} |")

    # 2) coordinates + per-dimension difference
    print("\n**Coordinates + per-dim difference Δ(q−p):**\n")
    cols = ["dim", "QUERY"]
    for k in range(K):
        cols += [f"P{k+1} coord", f"P{k+1} Δ"]
    print("| " + " | ".join(cols) + " |")
    print("|" + "---:|" * len(cols))
    for d in range(N):
        row = [str(d), f"{qe[d]:+.4f}"]
        for k in range(K):
            row += [f"{embs[k][d]:+.4f}", f"{qe[d]-embs[k][d]:+.4f}"]
        print("| " + " | ".join(row) + " |")
