"""Eval harness — two evals, reported SEPARATELY (see notes/eval_plan.md).
   1) Retrieval eval  — deterministic (context-recall / hit@k / MRR)
   2) Generation eval — LLM-judge (faithfulness/correctness/citation) + deterministic
                        (abstention / over-abstention / format / latency)"""
import json, re, time, subprocess, datetime, statistics
from collections import defaultdict
import pathlib
import rag

BASE = pathlib.Path(__file__).parent
JUDGE_MODEL = rag.CLAUDE_MODEL  # NOTE: same family as generator -> self-leniency risk
                                # (see corpus paper 2607.10626); judge-validation mitigates it.
ID_RE = re.compile(r"\[\d{4}\.\d{4,5}\]")


def load_golden():
    return json.loads((BASE / "data/golden_set.json").read_text())


def git_sha():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"],
                                       cwd=str(BASE), stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return "nogit"


def config_stamp():
    docs = json.loads((BASE / "data/papers.json").read_text())
    return {"voyage_model": rag.VOYAGE_MODEL, "claude_model": rag.CLAUDE_MODEL,
            "judge_model": JUDGE_MODEL, "k": rag.K, "corpus_size": len(docs),
            "git_sha": git_sha(),
            "timestamp": datetime.datetime.now().isoformat(timespec="seconds")}


# ---------- 1) RETRIEVAL EVAL (deterministic) ----------
def retrieval_eval(golden, k=rag.K):
    answerable = [r for r in golden if r.get("gold_ids")]
    by_type, rows = defaultdict(list), []
    for r in answerable:
        ids = [h["id"] for h in rag.retrieve(r["q"], k)]
        rank = next((i + 1 for i, x in enumerate(ids) if x in r["gold_ids"]), None)
        rows.append({"id": r["id"], "type": r["type"], "hit": rank is not None, "rank": rank})
        by_type[r["type"]].append(rank is not None)
    n = len(rows)
    return {"n": n,
            "context_recall": round(sum(x["hit"] for x in rows) / n, 3),
            "mrr": round(sum((1.0 / x["rank"]) if x["rank"] else 0 for x in rows) / n, 3),
            "by_type": {t: round(sum(v) / len(v), 3) for t, v in by_type.items()},
            "misses": [x["id"] for x in rows if not x["hit"]]}


# ---------- 2) GENERATION EVAL ----------
JUDGE_SYS = """You are a strict evaluator of a RAG answer. Return ONLY a JSON object, no prose:
{"faithful": true/false, "faithful_reason": "<one short sentence>",
 "correct": true/false, "correct_reason": "<one short sentence>",
 "citations_valid": true/false, "citations_reason": "<one short sentence>"}
- faithful: every factual claim in ANSWER is supported by CONTEXT (no outside facts).
- correct: ANSWER conveys the same key information as REFERENCE.
- citations_valid: each [arXiv id] cited in ANSWER actually supports the specific claim it is attached to, per CONTEXT.
Each *_reason must briefly justify the verdict."""


def judge(answer, context, reference):
    """LLM-as-judge. Instrumented as a Langfuse generation span so the judge's
    input/output/reasoning is auditable (the eval is observable, not just the RAG)."""
    user = f"CONTEXT:\n{context}\n\nREFERENCE:\n{reference}\n\nANSWER:\n{answer}"
    with rag.lf.start_as_current_observation(
            name="judge", as_type="generation", model=JUDGE_MODEL,
            input=[{"role": "system", "content": JUDGE_SYS},
                   {"role": "user", "content": user}]) as gen:
        msg = rag.claude.messages.create(model=JUDGE_MODEL, max_tokens=400,
                                         system=JUDGE_SYS,
                                         messages=[{"role": "user", "content": user}])
        txt = re.sub(r"^```(json)?|```$", "", msg.content[0].text.strip()).strip()
        try:
            d = json.loads(txt)
            out = {k: bool(d.get(k)) for k in ("faithful", "correct", "citations_valid")}
            out.update({k: d.get(k, "") for k in
                        ("faithful_reason", "correct_reason", "citations_reason")})
        except Exception:
            out = {"faithful": None, "correct": None, "citations_valid": None}
        gen.update(output=out, usage_details={"input": msg.usage.input_tokens,
                                              "output": msg.usage.output_tokens})
        return out


def is_abstention(ans):
    return ans.strip().startswith("NOT_IN_CORPUS")


def format_ok(ans):
    return ("Sources:" in ans) and bool(ID_RE.search(ans))


def _mean(xs):
    return round(sum(xs) / len(xs), 3) if xs else None


def generation_eval(golden):
    answerable = [r for r in golden if r.get("gold_ids")]
    abstain = [r for r in golden if r["type"] == "abstention"]
    faith, corr, cite, fmt, over, lat, per_row = [], [], [], [], [], [], []

    for r in answerable:
        t0 = time.time()
        ans, hits = rag.query(r["q"])
        lat.append(time.time() - t0)
        if is_abstention(ans):
            over.append(1)                                  # wrongly refused an answerable Q
            per_row.append({"id": r["id"], "over_abstention": True})
            continue
        over.append(0)
        fmt.append(1 if format_ok(ans) else 0)
        j = judge(ans, rag.build_context(hits), r["reference"])
        for key, bucket in (("faithful", faith), ("correct", corr), ("citations_valid", cite)):
            if j.get(key) is not None:
                bucket.append(1 if j[key] else 0)
        per_row.append({"id": r["id"], **j})

    abst = [1 if is_abstention(rag.query(r["q"])[0]) else 0 for r in abstain]
    lat_sorted = sorted(lat)
    return {"answerable_n": len(answerable), "abstention_n": len(abstain),
            "faithfulness": _mean(faith), "answer_correctness": _mean(corr),
            "citation_accuracy": _mean(cite), "format_compliance": _mean(fmt),
            "over_abstention_rate": _mean(over), "abstention_accuracy": _mean(abst),
            "latency_mean_s": round(statistics.mean(lat), 2) if lat else None,
            "latency_p95_s": round(lat_sorted[max(0, int(len(lat) * 0.95) - 1)], 2) if lat else None,
            "per_row": per_row}


def save_run(results):
    runs = BASE / "eval_runs"; runs.mkdir(exist_ok=True)
    cfg = results["config"]
    f = runs / f"{cfg['timestamp'].replace(':', '')}-{cfg['git_sha']}.json"
    f.write_text(json.dumps(results, indent=2))
    return f


if __name__ == "__main__":
    golden = load_golden()
    cfg = config_stamp()
    ret = retrieval_eval(golden)
    gen = generation_eval(golden)

    print("=== CONFIG ===")
    for k, v in cfg.items():
        print(f"  {k}: {v}")
    print("\n=== RETRIEVAL EVAL ===")
    print(f"  context-recall@{rag.K} : {ret['context_recall']}   MRR: {ret['mrr']}")
    print(f"  by type: {ret['by_type']}")
    print(f"  misses : {ret['misses']}")
    print("\n=== GENERATION EVAL ===")
    for m in ("faithfulness", "answer_correctness", "citation_accuracy",
              "format_compliance", "over_abstention_rate", "abstention_accuracy",
              "latency_mean_s", "latency_p95_s"):
        print(f"  {m:<20} {gen[m]}")

    f = save_run({"config": cfg, "retrieval": ret, "generation": gen})
    print(f"\nsaved -> {f.relative_to(BASE)}")
    rag.lf.flush()
