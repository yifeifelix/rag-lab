"""Fast checks for capstone/rag_system.py: keyword search only and a fake writer,
so no models are downloaded and no LLM is called."""

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("rag_system", ROOT / "capstone" / "rag_system.py")
rs = importlib.util.module_from_spec(spec)
sys.modules["rag_system"] = rs          # dataclasses look their module up here
spec.loader.exec_module(rs)

KEYWORDS_ONLY = dict(use_meaning_search=False, use_keyword_search=True, use_reranker=False)


def fake_writer(prompt, system=None, temperature=0.0):
    if "search queries" in prompt:                      # the multi-query rewrite request
        return "1. sleep delay seconds\n2. pause execution"
    return "Use time.sleep [1]." if "sleep" in prompt else rs.REFUSAL


@pytest.fixture(scope="module")
def rag():
    return rs.RAGSystem.from_path(settings=rs.Settings(**KEYWORDS_ONLY), writer=fake_writer, verbose=False)


def test_cards_stay_inside_sections_and_size():
    text = "# Title\n\nIntro.\n\n## first\n\n" + "a" * 50 + "\n\n## second\n\n" + "b" * 250
    cards = rs.split_into_cards(rs.Document("d", "Doc", text), size=100, overlap=20)
    assert all(len(c.text) <= 100 for c in cards)
    assert {c.section for c in cards} == {"Title", "first", "second"}
    assert not any("a" in c.text and "b" in c.text for c in cards)     # never mixes sections
    long_parts = [c.text for c in cards if c.section == "second"]
    assert len(long_parts) == 3 and long_parts[0][-20:] == long_parts[1][:20]   # overlap kept
    with pytest.raises(ValueError):
        rs.split_into_cards(rs.Document("d", "Doc", text), size=100, overlap=100)


def test_loads_a_folder_of_notes(tmp_path):
    (tmp_path / "team").mkdir()
    (tmp_path / "team" / "holidays.md").write_text("# Holiday rules\n\nEveryone gets 28 days.")
    (tmp_path / "ignore.pdf").write_text("not text")
    docs = rs.load_documents(tmp_path)
    assert [(d.doc_id, d.title) for d in docs] == [("team/holidays.md", "Holiday rules")]
    with pytest.raises(FileNotFoundError):
        rs.load_documents(tmp_path / "missing")


def test_rrf_rewards_agreement():
    fused = dict(rs.reciprocal_rank_fusion([[1, 2], [2, 3]], k=60))
    assert fused[2] == pytest.approx(1 / 62 + 1 / 61)
    assert max(fused, key=fused.get) == 2


def test_keyword_search_and_answer(rag):
    answer = rag.ask("time.sleep delay execution")
    assert answer.cards[0].doc_id == "py.time"
    assert answer.citations == [1] and not answer.bad_citations and not answer.refused
    assert "[1] (from py.time: " in answer.trace["prompt"]
    assert "time.sleep" in str(answer)


def test_refusal_and_bad_citation_detection():
    card = rs.Card("d#0", "d", "Doc", "", "text")
    assert rs.Answer("q", rs.REFUSAL, [card], [1.0]).refused
    assert rs.Answer("q", "I don\u2019t know based on the provided sources.", [card], [1.0]).refused
    assert not rs.Answer("q", None, [card], [1.0]).refused
    assert rs.Answer("q", "Yes [1][3].", [card], [1.0]).bad_citations == [3]
    assert rs.cited_numbers("A [2], B [1, 3] and C [4][2].") == [1, 2, 3, 4]


def test_multi_query_uses_the_rewrites(rag):
    rag.settings.multi_query = True
    try:
        trace = {}
        rag.search("make my script stop for a bit", trace=trace)
        assert trace["questions"] == ["make my script stop for a bit", "sleep delay seconds", "pause execution"]
        assert len(trace["keywords"]) == 3
    finally:
        rag.settings.multi_query = False


def test_evaluate_reports_metrics(rag):
    qa = [json.loads(line) for line in (ROOT / "data/python_docs/qa.jsonl").read_text().splitlines()]
    report = rag.evaluate(qa)
    assert report["questions"] == 42 and report["recall@5"] > 0.8 and report["mrr"] > 0.7
    answered = rag.evaluate([{"question": "time.sleep", "relevant_doc_ids": ["py.time"]},
                             {"question": "contract renewal fee", "relevant_doc_ids": []}], answers=True)
    assert answered["answers_ok"] == 1.0


def test_command_line_without_writer(capsys, monkeypatch):
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    assert rs.main(["--no-meaning", "--no-rerank", "--quiet", "ask", "json.dumps"]) == 0
    out = capsys.readouterr().out
    assert "no writer configured" in out and "py.json" in out
