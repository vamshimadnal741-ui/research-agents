import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.llm import MockLLM, parse_json
from src.agents import FactChecker
from src.pipeline import ResearchPipeline


def fake_search(query):
    return [{"title": f"Page {i}", "url": f"https://example.com/{i}", "snippet": "x" * 500} for i in (1, 2, 3)]


def test_parse_json_handles_fences_and_chatter():
    assert parse_json('Sure!\n```json\n[1, 2]\n```') == [1, 2]
    assert parse_json("not json") is None


def test_pipeline_end_to_end_with_mock():
    res = ResearchPipeline(MockLLM(), fake_search).run("test topic")
    assert len(res.queries) == 3
    assert 1 <= len(res.sources) <= 6          # duplicates across queries removed
    assert len({s.url for s in res.sources}) == len(res.sources)
    assert [t["agent"] for t in res.trace] == ["Planner", "Researcher", "Summarizer", "FactChecker", "Writer"]
    assert "## Sources" in res.report and "[1]" in res.report
    assert res.grounding_score == 0.33         # 1 of 3 mock claims fully supported


def test_factchecker_downgrades_uncited_claims():
    class Liar:
        def complete(self, p):
            return '[{"id": 1, "claim": "A", "source_ids": [], "verdict": "supported"}, {"id": 2, "claim": "B", "source_ids": [99], "verdict": "supported"}]'
    checks = FactChecker(Liar()).run("q", {1: "note"})
    assert len(checks) == 2 and all(c["verdict"] == "unsupported" for c in checks)


def test_no_sources_does_not_crash():
    res = ResearchPipeline(MockLLM(), lambda q: []).run("anything")
    assert res.sources == [] and "No claims" in res.report
