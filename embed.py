import json, pathlib, time, voyageai, chromadb
from dotenv import load_dotenv

load_dotenv(pathlib.Path(__file__).parent / ".env")

MODEL = "voyage-3"
BATCH = 32            # ~8K tokens/batch -> fits the free-tier 10K TPM cap
MAX_RETRIES = 8

def embed_batch(vo, chunk):
    for attempt in range(MAX_RETRIES):
        try:
            return vo.embed(chunk, model=MODEL, input_type="document").embeddings
        except voyageai.error.RateLimitError:
            wait = 25
            print(f"    rate-limited, waiting {wait}s (attempt {attempt+1}/{MAX_RETRIES})")
            time.sleep(wait)
    raise RuntimeError("still rate-limited after retries")

def main():
    docs = json.loads(pathlib.Path("data/papers.json").read_text())
    texts = [f"{d['title']}. {d['abstract']}" for d in docs]

    vo = voyageai.Client()
    embeddings = []
    for i in range(0, len(texts), BATCH):
        embeddings += embed_batch(vo, texts[i:i + BATCH])
        print(f"  embedded {min(i + BATCH, len(texts))}/{len(texts)}")

    client = chromadb.PersistentClient("data/chroma")
    # fresh build each run
    try:
        client.delete_collection("arxiv_rag")
    except Exception:
        pass
    col = client.create_collection("arxiv_rag")

    col.add(
        ids=[d["id"] for d in docs],
        embeddings=embeddings,
        documents=texts,
        metadatas=[{"title": d["title"], "url": d["url"], "date": d["date"]} for d in docs],
    )
    print(f"\nindexed {col.count()} papers -> data/chroma/ (model={MODEL}, dim={len(embeddings[0])})")

if __name__ == "__main__":
    main()
