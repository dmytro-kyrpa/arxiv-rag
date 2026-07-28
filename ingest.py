import arxiv, re, json, pathlib

QUERY = ('cat:cs.CL AND (abs:"retrieval-augmented" OR abs:"RAG" '
         'OR abs:"LLM evaluation" OR abs:"retrieval augmented generation")')
MAX_RESULTS = 500


def clean(text: str) -> str:
    text = re.sub(r"\s+", " ", text)          # collapse whitespace/newlines
    text = re.sub(r"\$[^$]*\$", "", text)     # strip inline LaTeX math
    return text.strip()


def fetch():
    client = arxiv.Client(page_size=100, delay_seconds=3, num_retries=3)
    search = arxiv.Search(query=QUERY, max_results=MAX_RESULTS,
                          sort_by=arxiv.SortCriterion.SubmittedDate)
    seen, docs = set(), []
    for r in client.results(search):
        sid = r.get_short_id().split("v")[0]          # strip version -> dedup key
        if sid in seen:
            continue
        abstract = clean(r.summary)
        if len(abstract) < 50:                        # skip empty/broken abstracts
            continue
        seen.add(sid)
        docs.append({
            "id": sid,
            "title": clean(r.title),
            "abstract": abstract,
            "authors": [a.name for a in r.authors][:5],
            "date": r.published.date().isoformat(),
            "url": r.entry_id,
        })
    return docs


if __name__ == "__main__":
    docs = fetch()
    pathlib.Path("data/papers.json").write_text(json.dumps(docs, indent=2))
    print(f"saved {len(docs)} papers -> data/papers.json")
    for d in docs[:2]:                                # peek
        print(f"\n[{d['id']}] {d['title']}\n  {d['abstract'][:160]}...")
