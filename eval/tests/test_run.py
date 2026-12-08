import asyncio

from app.llm_fake import FAKE_ANSWER
from app.pipelines.schemas import REFUSAL, ContextEvent, DoneEvent
from conftest import item, rc

from docchat_eval.run import run_items

PRICE = {"input": 1.0, "output": 1.0}


def fake_pipeline(question: str):
    async def events():
        if question == "boom?":
            raise RuntimeError("provider down")
        yield ContextEvent(chunks=[rc("b.pdf", 1), rc("a.pdf", 3)])
        refused = question == "unknown?"
        yield DoneEvent(
            answer=REFUSAL if refused else FAKE_ANSWER,
            refused=refused,
            citation_errors=0,
            latency_ms=50,
            usage={"input_tokens": 500_000, "output_tokens": 500_000},
        )

    return events()


async def fixed_judge(_item, _result):
    return {"faithfulness": 1.0, "answer_relevancy": 0.5, "context_precision": 0.25}


def test_run_items_scores_answerable_and_records_errors():
    items = [
        item(id="ok"),
        item(id="neg", answerable=False, question="unknown?"),
        item(id="err", question="boom?"),
    ]
    ok, neg, err = asyncio.run(run_items(fake_pipeline, items, PRICE, fixed_judge))

    assert ok["hit"] is True and ok["rr"] == 0.5 and ok["faithfulness"] == 1.0
    assert ok["cost_usd"] == 1.0 and ok["retrieved"] == ["b.pdf#p1", "a.pdf#p3"]
    # unanswerable + refused: right call, but no retrieval target and nothing for Ragas to judge
    assert neg["refusal_correct"] is True and neg["hit"] is None and neg["faithfulness"] is None
    assert err["error"] == "RuntimeError: provider down" and err["refused"] is None


def test_run_items_without_judge_leaves_scores_empty():
    [ok] = asyncio.run(run_items(fake_pipeline, [item()], PRICE, judge=None))
    assert ok["hit"] is True and ok["faithfulness"] is None
