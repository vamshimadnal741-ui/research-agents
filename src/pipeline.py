"""Orchestrator: Planner -> Researcher -> Summarizer -> FactChecker -> Writer."""
import time
from dataclasses import dataclass, field
from .agents import Planner, Researcher, Summarizer, FactChecker, Writer


@dataclass
class Result:
    question: str
    queries: list = field(default_factory=list)
    sources: list = field(default_factory=list)
    notes: dict = field(default_factory=dict)
    checks: list = field(default_factory=list)
    report: str = ""
    grounding_score: float = 0.0
    trace: list = field(default_factory=list)


class ResearchPipeline:
    def __init__(self, llm, search_fn, fetch_fn=None, n_queries=3, max_sources=6):
        self.planner = Planner(llm, n_queries)
        self.researcher = Researcher(search_fn, fetch_fn, max_sources)
        self.summarizer = Summarizer(llm)
        self.checker = FactChecker(llm)
        self.writer = Writer(llm)

    def run(self, question, progress=None):
        res = Result(question=question)

        def step(name, fn, detail):
            if progress:
                progress(name)
            t = time.time()
            out = fn()
            res.trace.append({"agent": name, "seconds": round(time.time() - t, 2), "detail": detail(out)})
            return out

        res.queries = step("Planner", lambda: self.planner.run(question), lambda o: f"{len(o)} queries")
        res.sources = step("Researcher", lambda: self.researcher.run(res.queries), lambda o: f"{len(o)} sources")
        res.notes = step("Summarizer", lambda: self.summarizer.run(question, res.sources), lambda o: f"{len(o)} notes")
        res.checks = step("FactChecker", lambda: self.checker.run(question, res.notes, {s.id: s.text for s in res.sources}), lambda o: f"{len(o)} claims checked")
        body = step("Writer", lambda: self.writer.run(question, res.notes, res.checks), lambda o: f"{len(o.split())} words")

        if res.checks:
            res.grounding_score = round(sum(c["verdict"] == "supported" for c in res.checks) / len(res.checks), 2)
        refs = "\n".join(f"[{s.id}] {s.title}: {s.url}" for s in res.sources)
        res.report = f"# {question}\n\n{body}\n\n## Sources\n{refs}\n" if refs else f"# {question}\n\n{body}\n"
        return res
