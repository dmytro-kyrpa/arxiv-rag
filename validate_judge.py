"""Judge validation — sample N answerable questions, generate + judge them, and
compare the LLM-judge's faithfulness verdict to HUMAN labels. Only after the judge
agrees with human labels do we trust the generation-eval numbers.

Flow:
  1) run this -> writes data/judge_validation.md (review sheet) + .json
  2) put human labels in data/judge_labels.json  e.g. {"g05": true, "g13": false}
  3) run again -> prints agreement % between judge and human."""
import json, pathlib, random
import rag
import eval as ev

BASE = pathlib.Path(__file__).parent
N = 5


def build_sheet():
    golden = [r for r in ev.load_golden() if r.get("gold_ids")]
    random.seed(42)
    sample = random.sample(golden, N)
    rows = []
    for r in sample:
        ans, hits = rag.query(r["q"])
        j = ev.judge(ans, rag.build_context(hits), r["reference"])
        rows.append({"id": r["id"], "q": r["q"], "answer": ans,
                     "context_ids": [h["id"] for h in hits],
                     "judge_faithful": j.get("faithful")})
    md = ["# Judge Validation Sheet\n",
          "Read each ANSWER against its retrieved context. Is every claim supported? (faithful yes/no)\n",
          "Put labels in `data/judge_labels.json` as `{\"g05\": true, ...}` then re-run for agreement.\n"]
    for row in rows:
        md += [f"## {row['id']}  (judge says faithful={row['judge_faithful']})",
               f"**Q:** {row['q']}", f"**Retrieved:** {row['context_ids']}",
               f"**Answer:**\n{row['answer']}\n", "**Your label (faithful yes/no):** ____\n"]
    (BASE / "data/judge_validation.md").write_text("\n".join(md))
    (BASE / "data/judge_validation.json").write_text(json.dumps(rows, indent=2))
    return rows


def agreement():
    lp = BASE / "data/judge_labels.json"
    if not lp.exists():
        return None
    rows = json.loads((BASE / "data/judge_validation.json").read_text())
    human = json.loads(lp.read_text())
    matched = [(r["id"], bool(r["judge_faithful"]), bool(human[r["id"]]))
               for r in rows if r["id"] in human]
    agree = sum(1 for _, j, h in matched if j == h)
    return {"n": len(matched), "agree": agree,
            "agreement_pct": round(agree / len(matched), 3) if matched else None,
            "detail": [{"id": i, "judge": j, "human": h} for i, j, h in matched]}


if __name__ == "__main__":
    rows = build_sheet()
    print("Judge verdicts on sample:")
    for r in rows:
        print(f"  {r['id']}: judge_faithful={r['judge_faithful']}  retrieved={r['context_ids']}")
    a = agreement()
    print("\nagreement vs human labels:",
          a if a else "(no data/judge_labels.json yet - fill it and re-run)")
    rag.lf.flush()
