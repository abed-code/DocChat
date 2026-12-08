from docchat_eval.report import render_table, summarize


def rec(**kw):
    base = dict(
        id="q",
        answerable=True,
        refused=False,
        refusal_correct=True,
        hit=True,
        rr=1.0,
        citation_errors=0,
        latency_ms=100,
        cost_usd=0.001,
        faithfulness=1.0,
        answer_relevancy=0.8,
        context_precision=0.5,
        error=None,
    )
    return base | kw


def test_summarize_scores_answerable_and_skips_errors():
    records = [
        rec(latency_ms=100),
        rec(hit=False, rr=0.0, faithfulness=0.0, latency_ms=300, citation_errors=2),
        # unanswerable: no retrieval target, no Ragas scores
        rec(
            answerable=False,
            refused=True,
            hit=None,
            rr=None,
            faithfulness=None,
            answer_relevancy=None,
            context_precision=None,
            latency_ms=200,
        ),
        rec(error="boom", hit=None, rr=None, latency_ms=None, cost_usd=None),
    ]
    row = summarize("baseline", "hybrid", records)
    assert row["n"] == 4 and row["errors"] == 1
    assert row["hit@6"] == 0.5 and row["MRR"] == 0.5
    assert row["faithfulness"] == 0.5
    assert row["refusal acc."] == 1.0
    assert row["citation errors/answer"] == 1.0  # 2 answered (the refusal is excluded)
    assert row["p50 ms"] == 200


def test_summarize_with_no_ragas_scores_gives_none():
    row = summarize("baseline", "hybrid", [rec(faithfulness=None)])
    assert row["faithfulness"] is None


def test_render_table_has_row_per_combo():
    rows = [summarize(p, m, [rec()]) for p in ("baseline", "graph") for m in ("hybrid", "vector")]
    table = render_table(rows).splitlines()
    assert table[0].startswith("| pipeline | mode | n |")
    assert len(table) == 2 + 4  # header, separator, one line per combo
    assert "| graph | vector |" in table[-1]
    assert "| – |" not in table[-1] and "| 1.00 |" in table[-1]


def test_render_table_shows_missing_values_as_dash():
    table = render_table([summarize("baseline", "hybrid", [rec(faithfulness=None)])])
    assert "| – |" in table
