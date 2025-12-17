import os

import requests
from bs4 import BeautifulSoup

from ..security import audit_log, sanitize_text, validate_output

def scrape_top_snippets(query: str, limit: int = 5):
    """
    Simple Google-style scraper (placeholder).
    Replace this with SerpAPI, Bing Web Search, or PubMed APIs for production.
    """
    query = sanitize_text(query, max_length=256)
    limit = min(max(limit, 1), 10)
    try:
        url = f"https://www.google.com/search?q={query.replace(' ', '+')}"
        headers = {"User-Agent": "Mozilla/5.0"}
        r = requests.get(
            url,
            headers=headers,
            timeout=10,
            verify=os.getenv("REQUESTS_VERIFY_SSL", "1") in {"1", "true", "True"},
        )
        soup = BeautifulSoup(r.text, "html.parser")

        snippets = []
        for g in soup.select("div.g"):
            title = g.select_one("h3")
            desc = g.select_one(".VwiC3b")
            if title and desc:
                snippets.append({
                    "title": validate_output(title.text),
                    "snippet": validate_output(desc.text[:400]),
                    "url": g.find("a")["href"] if g.find("a") else None
                })
            if len(snippets) >= limit:
                break
        audit_log("web_scrape", {"query": query, "results": len(snippets)})
        return snippets
    except Exception as e:
        return [{"error": str(e)}]
