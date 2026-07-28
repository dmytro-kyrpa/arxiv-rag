import sys, pathlib, voyageai, chromadb
from dotenv import load_dotenv

load_dotenv(pathlib.Path(__file__).parent / ".env")
col = chromadb.PersistentClient("data/chroma").get_collection("arxiv_rag")

print(f"papers indexed: {col.count()}\n")

# show one stored record in full
one = col.get(limit=1, include=["documents", "metadatas", "embeddings"])
print("--- one stored record ---")
print("id:      ", one["ids"][0])
print("title:   ", one["metadatas"][0]["title"])
print("url:     ", one["metadatas"][0]["url"])
print("vector:  ", [round(x, 4) for x in one["embeddings"][0][:6]], f"... ({len(one['embeddings'][0])} dims)")
print("text[:120]:", one["documents"][0][:120], "...\n")

# optional: run a search from the command line
if len(sys.argv) > 1:
    q = " ".join(sys.argv[1:])
    qe = voyageai.Client().embed([q], model="voyage-3", input_type="query").embeddings[0]
    res = col.query(query_embeddings=[qe], n_results=5)
    print(f"--- search: {q!r} ---")
    for i, (id_, m, d) in enumerate(zip(res["ids"][0], res["metadatas"][0], res["distances"][0]), 1):
        print(f"  {i}. dist={d:.3f}  [{id_}]  {m['title'][:70]}")
