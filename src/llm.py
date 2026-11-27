"""LLM wrapper: real Gemini client plus an offline MockLLM used for tests and demos."""
import json, os, re, time


def parse_json(text):
    """Pull the first JSON list/object out of an LLM reply (handles ```json fences and chatter)."""
    if not text:
        return None
    text = re.sub(r"```(?:json)?", "", text)
    for opener, closer in (("[", "]"), ("{", "}")):
        start, end = text.find(opener), text.rfind(closer)
        if start != -1 and end > start:
            try:
                return json.loads(text[start:end + 1])
            except json.JSONDecodeError:
                continue
    return None


class GeminiLLM:
    def __init__(self, model=None, retries=3):
        from google import genai
        key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        if not key:
            raise RuntimeError("Set GEMINI_API_KEY (free key: https://aistudio.google.com/apikey) or use --mock.")
        self.client = genai.Client(api_key=key)
        self.model = model or os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
        self.retries = retries

    def complete(self, prompt):
        for attempt in range(self.retries):
            try:
                r = self.client.models.generate_content(model=self.model, contents=prompt)
                return r.text or ""
            except Exception:
                if attempt == self.retries - 1:
                    raise
                time.sleep(2 ** attempt * 2)  # back off on rate limits


class MockLLM:
    """Deterministic fake model. Routes on the [AGENT] tag each prompt starts with."""

    def complete(self, prompt):
        if prompt.startswith("[PLANNER]"):
            q = prompt.split("Question:", 1)[1].strip()
            return json.dumps([f"{q} overview", f"{q} key facts", f"{q} recent developments"])
        if prompt.startswith("[SUMMARIZER]"):
            n = len(re.findall(r"^SOURCE \d+:", prompt, flags=re.M))
            return json.dumps([{"id": i, "note": f"Mock note about source {i}."} for i in range(1, n + 1)])
        if prompt.startswith("[FACTCHECKER]"):
            n = len(re.findall(r"^NOTE \d+:", prompt, flags=re.M))
            ok = [1] if n >= 1 else []
            return json.dumps([
                {"claim": "Mock claim A", "source_ids": ok, "verdict": "supported"},
                {"claim": "Mock claim B", "source_ids": [n] if n else [], "verdict": "weak"},
                {"claim": "Mock claim C", "source_ids": [], "verdict": "unsupported"},
            ])
        if prompt.startswith("[VERIFIER]"):
            return json.dumps([
                {"id": 1, "source_ids": [1], "verdict": "supported"},
                {"id": 2, "source_ids": [1], "verdict": "weak"},
                {"id": 3, "source_ids": [], "verdict": "unsupported"},
            ])
        if prompt.startswith("[WRITER]"):
            return "## Summary\nMock claim A is well supported [1]. Mock claim B has limited evidence [1]."
        return ""


def get_llm(mock=False):
    return MockLLM() if mock else GeminiLLM()
