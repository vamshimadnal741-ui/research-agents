"""CLI:  python main.py "your question"   (add --mock to run offline without an API key)"""
import argparse
from pathlib import Path
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass
from src.llm import get_llm
from src.pipeline import ResearchPipeline
from src.tools import web_search, fetch_text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("--mock", action="store_true", help="use the offline mock LLM")
    ap.add_argument("--out", default="reports/report.md")
    a = ap.parse_args()

    pipe = ResearchPipeline(get_llm(a.mock), web_search, fetch_text)
    res = pipe.run(a.question, progress=lambda n: print(f"-> {n} agent working..."))
    print("\n" + res.report)
    print(f"Grounding score: {res.grounding_score:.0%} of claims fully supported")
    for t in res.trace:
        print(f"  {t['agent']:<12} {t['seconds']:>6}s  {t['detail']}")
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(res.report, encoding="utf-8")
    print("Saved:", out)


if __name__ == "__main__":
    main()
