"""Search and page-fetch tools. Web search via DuckDuckGo (ddgs), falling back to Wikipedia."""
import re
import requests

HEADERS = {"User-Agent": "research-agents/1.0 (student project)"}


def wikipedia_search(query, max_results=4):
    r = requests.get("https://en.wikipedia.org/w/api.php", headers=HEADERS, timeout=10, params={
        "action": "query", "format": "json", "generator": "search", "gsrsearch": query,
        "gsrlimit": max_results, "prop": "extracts", "exintro": 1, "explaintext": 1, "exlimit": "max"})
    pages = (r.json().get("query") or {}).get("pages", {})
    out = []
    for p in sorted(pages.values(), key=lambda p: p.get("index", 0)):
        title = p.get("title", "")
        out.append({"title": title, "url": "https://en.wikipedia.org/wiki/" + title.replace(" ", "_"),
                    "snippet": p.get("extract", "")})
    return out


def web_search(query, max_results=4):
    try:
        from ddgs import DDGS
        res = DDGS().text(query, max_results=max_results) or []
        out = [{"title": x.get("title", ""), "url": x.get("href", ""), "snippet": x.get("body", "")} for x in res]
        if out:
            return out
    except Exception:
        pass
    return wikipedia_search(query, max_results)


def fetch_text(url, limit=2500):
    """Download a page and return plain text (best effort; returns '' on any failure)."""
    try:
        r = requests.get(url, headers=HEADERS, timeout=8)
        if "text/html" not in r.headers.get("content-type", ""):
            return ""
        html = re.sub(r"(?is)<(script|style|noscript).*?</\1>", " ", r.text)
        text = re.sub(r"\s+", " ", re.sub(r"(?s)<[^>]+>", " ", html)).strip()
        return text[:limit]
    except Exception:
        return ""
