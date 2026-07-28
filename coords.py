import sys, pathlib, voyageai, chromadb
from dotenv import load_dotenv

load_dotenv(pathlib.Path(__file__).parent / ".env")
vo = voyageai.Client()
col = chromadb.PersistentClient("data/chroma").get_collection("arxiv_rag")

q = " ".join(sys.argv[1:]) or "graph-based retrieval augmented generation"
N = 12  # how many of the 1024 coordinates to show

qe = vo.embed([q], model="voyage-3", input_type="query").embeddings[0]
res = col.query(query_embeddings=[qe], n_results=3,
                include=["metadatas", "distances", "embeddings"])
papers = res["embeddings"][0]
ids = res["ids"][0]
dists = res["distances"][0]

print(f"QUERY: {q!r}\n")
print("Aligned coordinates (query vs the 3 retrieved papers):\n")
header = f"{'dim':>4} | {'QUERY':>9} | " + " | ".join(f"{i}:{ids[i-1]}"[:9].rjust(9) for i in range(1, 4))
print(header)
print("-" * len(header))
for d in range(N):
    row = f"{d:>4} | {qe[d]:+9.4f} | " + " | ".join(f"{papers[p][d]:+9.4f}" for p in range(3))
    print(row)

print("\ndistance to query (over ALL 1024 dims):")
for p in range(3):
    print(f"  {p+1}:{ids[p]}  dist={dists[p]:.3f}")
