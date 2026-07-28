"""Run the eval as a Langfuse Dataset Run (Experiment).
Shows under: Langfuse -> Datasets -> arxiv-rag-golden -> Runs
(per-item scores + auto-aggregated run scores — no JSON diving)."""
import datetime, pathlib
from dotenv import load_dotenv
load_dotenv(pathlib.Path(__file__).parent / ".env")
from langfuse import get_client, Evaluation
import rag
import eval as ev

DATASET = "arxiv-rag-golden"


# --- task: run the RAG on each golden question ---
def task(*, item, **kwargs):
    ans, hits = rag.query(item.input["question"])
    return {"answer": ans,
            "retrieved_ids": [h["id"] for h in hits],
            "context": rag.build_context(hits)}


def _abstained(output):
    return output["answer"].strip().startswith("NOT_IN_CORPUS")


# --- evaluators (per item) ---
def retrieval_hit(*, input, output, expected_output, metadata, **kwargs):
    gold = (metadata or {}).get("gold_ids") or []
    if not gold:
        return []  # abstention items have no retrieval target
    hit = any(g in output["retrieved_ids"] for g in gold)
    return Evaluation(name="retrieval_hit", value=1 if hit else 0, data_type="NUMERIC")


def abstention(*, input, output, expected_output, metadata, **kwargs):
    is_abstain_item = (metadata or {}).get("type") == "abstention"
    if is_abstain_item:
        return Evaluation(name="abstained_correctly",
                          value=1 if _abstained(output) else 0, data_type="NUMERIC")
    # answerable: score = did NOT wrongly refuse
    return Evaluation(name="did_not_over_abstain",
                      value=0 if _abstained(output) else 1, data_type="NUMERIC")


def format_compliance(*, input, output, expected_output, metadata, **kwargs):
    if (metadata or {}).get("type") == "abstention" or _abstained(output):
        return []
    return Evaluation(name="format_ok",
                      value=1 if ev.format_ok(output["answer"]) else 0, data_type="NUMERIC")


def gen_quality(*, input, output, expected_output, metadata, **kwargs):
    if (metadata or {}).get("type") == "abstention" or _abstained(output):
        return []
    j = ev.judge(output["answer"], output["context"], expected_output)
    out = []
    for key, name, rkey in (("faithful", "faithfulness", "faithful_reason"),
                            ("correct", "answer_correctness", "correct_reason"),
                            ("citations_valid", "citation_accuracy", "citations_reason")):
        if j.get(key) is not None:
            out.append(Evaluation(name=name, value=1 if j[key] else 0,
                                  comment=j.get(rkey) or None, data_type="NUMERIC"))
    return out


if __name__ == "__main__":
    ds = get_client().get_dataset(DATASET)
    run_name = "run-" + datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    ds.run_experiment(
        name="arxiv-rag eval",
        run_name=run_name,
        description=f"voyage-3 / {rag.CLAUDE_MODEL} / k={rag.K} / git={ev.git_sha()}",
        task=task,
        evaluators=[retrieval_hit, abstention, format_compliance, gen_quality],
        max_concurrency=4,
        metadata={"git_sha": ev.git_sha(), "k": rag.K},
    )
    get_client().flush()
    print(f"experiment run '{run_name}' complete")
    print("View: Langfuse -> Datasets -> arxiv-rag-golden -> Runs")
