#!/usr/bin/env python3
"""MC4 daemon — Web-Retrieval-Agent (Contract wie MC3 vermutet).

Ablauf pro Query:
  1. Suchqueries aus der Natural-Language-Anfrage bauen (Heuristik + Modell).
  2. Keyless Web-Suche (DuckDuckGo HTML) + direkte URL-Fetches.
  3. Seiten zu Text reduzieren (HTML → Text), Chunks bilden.
  4. Qwen2.5-VL-3B: Antwortwert + minimale Quellen extrahieren (JSON).
  5. Verifikation: Wert muss wörtlich (normalisiert) im Seitentext stehen, sonst Refusal.
"""
from __future__ import annotations

import json
import os
import re
import socket
import sys
import time
import traceback
import urllib.parse
from pathlib import Path

INDEX_DIR = Path(os.environ.get("MC4_INDEX_DIR", "/app/index"))
MODELS_DIR = Path(os.environ.get("MC4_MODELS_DIR", "/models"))
VLM_MODEL = os.environ.get("MC4_VLM_MODEL", "Qwen/Qwen2.5-VL-3B-Instruct")
DEVICE = os.environ.get("MC4_DEVICE", "cuda")
FAKE = os.environ.get("MC4_FAKE_MODELS") == "1"

SOCK = INDEX_DIR / "server.sock"
PIDF = INDEX_DIR / "server.pid"

MAX_PAGES = 7
MAX_CHARS_PER_PAGE = 4000
MAX_CTX = 12000
UA = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"

SYSTEM = (
    "You answer a user's information request by reading web page excerpts. "
    'Reply with exactly one JSON object: {"answer": "<value only>", "urls": ["<source urls>"], "confidence": 0.0}\n'
    "Rules: the answer is the minimal exact value the user asked for (a number, name, version, date, price), "
    "copied character-for-character from the excerpts — no sentence, no explanation. "
    "Keep units/qualifiers only if they are part of the value. "
    "urls: only the excerpt URLs that literally contain the answer value; usually one. "
    "If the value is not present, return an empty answer and an empty urls list — never guess."
)


def log(*a):
    print(time.strftime("[server %H:%M:%S]"), *a, file=sys.stderr, flush=True)


# ---------------------------------------------------------------- models
class FakeVlm:
    def ask(self, prompt, max_new_tokens=200):
        return '{"answer": "", "urls": [], "confidence": 0.0}'


class Vlm:
    def __init__(self):
        import torch
        from transformers import AutoProcessor

        torch.backends.cudnn.enabled = False  # MIOpen-conv workaround (MI300X)
        src = str(MODELS_DIR / VLM_MODEL.split("/")[-1])
        if not Path(src).is_dir():
            src = VLM_MODEL
        is_local = Path(src).is_dir()
        log("loading VLM:", src)
        try:
            from transformers import Qwen2_5_VLForConditionalGeneration as Cls
        except ImportError:
            from transformers import Qwen2VLForConditionalGeneration as Cls
        self._torch = torch
        self.proc = AutoProcessor.from_pretrained(src, local_files_only=is_local)
        dtype = torch.bfloat16 if DEVICE != "cpu" else torch.float32
        try:
            self.model = Cls.from_pretrained(src, dtype=dtype, local_files_only=is_local)
        except TypeError:
            self.model = Cls.from_pretrained(src, torch_dtype=dtype, local_files_only=is_local)
        self.model.eval().to(DEVICE)

    def ask(self, prompt, max_new_tokens=200):
        import torch

        msgs = [{"role": "user", "content": [{"type": "text", "text": prompt}]}]
        text = self.proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = self.proc(text=[text], return_tensors="pt").to(DEVICE)
        with torch.inference_mode():
            out = self.model.generate(**inp, max_new_tokens=max_new_tokens, do_sample=False)
        trimmed = out[:, inp["input_ids"].shape[1]:]
        return self.proc.batch_decode(trimmed, skip_special_tokens=True)[0].strip()


MODELS = {"vlm": None}


class HeuristicModel:
    """Notfall-Modus ohne Modell: beantwortet Fragen per Muster/Regex aus den Seiten.

    Wird genutzt, wenn kein VLM geladen werden kann (keine Gewichte, kein Netz zum
    Modell-Download) — besser eine belegte Extraktion als eine leere Antwort.
    """

    VERSION = re.compile(r"\b\d+\.\d+(?:\.\d+)?(?:[a-z]+\d*)?\b")
    YEAR = re.compile(r"\b(1[6-9]\d{2}|20\d{2})\b")
    NUMBER = re.compile(r"\b\d{1,6}(?:[.,]\d+)?\b")

    def ask(self, prompt, max_new_tokens=200):
        # prompt enthält Frage + "#url:"-Blöcke; wir arbeiten direkt auf dem Text
        return "{}"

    def answer(self, query, pages):
        ql = query.lower()
        pages = [p for p in pages if _relevant(p["text"], query)] or pages
        spec = {t.lower() for t in _terms(query) if t.lower() not in GENERIC}
        best = ("", [], 0.0)
        if any(k in ql for k in ("version", "release", "newest", "latest")):
            rx = self.VERSION
        elif any(k in ql for k in ("year", "when", "wann")):
            rx = self.YEAR
        elif any(k in ql for k in ("how many", "how much", "number", "height", "price", "wie viel")):
            rx = self.NUMBER
        else:
            rx = None

        for p in pages:
            text = p["text"]
            if rx is not None:
                m = rx.search(text)
                if m:
                    return (m.group(0), [p["url"]], 0.35)
            # sonst: erster Satz, der ein Fragewort enthält
            for sent in re.split(r"(?<=[.!?])\s+", text):
                low = sent.lower()
                if (any(w in low for w in spec) and 3 < len(sent) < 160
                        and not low.startswith(("copyright", "privacy", "cookie"))):
                    return (sent.strip().rstrip("."), [p["url"]], 0.2)
        return best


def load_models():
    if FAKE:
        MODELS["vlm"] = FakeVlm()
        log("models ready (fake)")
        return
    try:
        MODELS["vlm"] = Vlm()
        log("models ready")
    except Exception as exc:  # noqa: BLE001
        log("model load failed -> heuristic mode:", repr(exc)[:160])
        MODELS["vlm"] = HeuristicModel()
        MODELS["heuristic"] = True


# ---------------------------------------------------------------- web
UA = ("Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) "
      "Chrome/124.0 Safari/537.36")

NOISE = {"what", "which", "who", "when", "where", "how", "many", "much", "is", "are",
         "the", "of", "in", "on", "for", "to", "a", "an", "does", "do", "did", "was",
         "wer", "wie", "viel", "ist", "der", "die", "das",
         "newest", "latest", "current", "stable", "version", "versions", "release",
         "releases", "package", "packages", "library", "module", "please", "tell", "give"}


WIKI_UA = "MC4WebAgent/1.0 (AMD AI League research agent; contact: kosi-it) python-requests"
_last_req = [0.0]


def _throttle(min_gap=0.4):
    import time

    gap = time.time() - _last_req[0]
    if gap < min_gap:
        time.sleep(min_gap - gap)
    _last_req[0] = time.time()


def http_get(url, timeout=6, as_json=False, headers=None, retries=1):
    import requests
    import time

    hdrs = {"User-Agent": UA}
    if headers:
        hdrs.update(headers)
    last = None
    for attempt in range(retries + 1):
        _throttle()
        try:
            r = requests.get(url, timeout=timeout, headers=hdrs)
            if r.status_code == 429 and attempt < retries:
                time.sleep(1.5 * (attempt + 1))
                continue
            r.raise_for_status()
            return r.json() if as_json else r.text
        except Exception as exc:
            last = exc
            if attempt < retries:
                time.sleep(0.8 * (attempt + 1))
    raise last


def html_to_text(html):
    try:
        from bs4 import BeautifulSoup

        soup = BeautifulSoup(html, "lxml")
        for tag in soup(["script", "style", "noscript", "iframe", "svg", "header", "footer", "nav", "form"]):
            tag.decompose()
        text = soup.get_text("\n")
    except Exception:
        text = re.sub(r"<script[\s\S]*?</script>", " ", html)
        text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"[ \t\xa0]+", " ", text)
    text = re.sub(r"\n{2,}", "\n", text)
    return text.strip()


def _resolve_bing(u):
    """Bing-Redirect (/ck/a?...u=a1<base64url>) auf die echte URL zurückführen."""
    import base64

    if "bing.com/ck/a" not in u:
        return u
    m = re.search(r"[?&]u=a1([A-Za-z0-9_\-]+)", u)
    if not m:
        return u
    raw = m.group(1) + "=" * (-len(m.group(1)) % 4)
    try:
        return base64.urlsafe_b64decode(raw).decode("utf-8", "replace")
    except Exception:
        return u


def html_lib_unescape(t):
    import html as _html

    return _html.unescape(t)


def _terms(query):
    words = [w for w in re.findall(r"[A-Za-z0-9][A-Za-z0-9\-\.\+#]*", query) if w.lower() not in NOISE]
    return words


def _pkg_name(query):
    """Paketnamen-Kandidat: bevorzugt kleingeschriebene, punkt-/bindestrichfreie Tokens."""
    cands = [w for w in _terms(query) if re.fullmatch(r"[A-Za-z][A-Za-z0-9_\-]{1,40}", w)]
    for w in reversed(cands):
        if w.lower() not in {"python", "package", "pypi", "pip", "latest", "stable", "version",
                             "npm", "node", "module", "library", "release", "current", "newest"}:
            return w
    return None


def pypi_page(query):
    name = _pkg_name(query)
    if not name:
        return []
    try:
        d = http_get(f"https://pypi.org/pypi/{name}/json", as_json=True)
    except Exception as exc:
        log("pypi lookup failed", name, repr(exc)[:80])
        return []
    info = d.get("info", {})
    releases = sorted(d.get("releases", {}).keys())[-8:]
    text = "\n".join([
        f"Package: {info.get('name')}",
        f"Latest version: {info.get('version')}",
        f"Summary: {info.get('summary')}",
        f"Requires Python: {info.get('requires_python')}",
        f"Home page: {info.get('home_page') or info.get('project_url')}",
        f"Recent release versions: {', '.join(releases)}",
    ])
    return [{"url": f"https://pypi.org/project/{info.get('name') or name}/", "text": text}]


def npm_page(query):
    name = _pkg_name(query)
    if not name:
        return []
    try:
        d = http_get(f"https://registry.npmjs.org/{name}/latest", as_json=True)
    except Exception as exc:
        log("npm lookup failed", name, repr(exc)[:80])
        return []
    text = "\n".join([
        f"Package: {d.get('name')}",
        f"Latest version: {d.get('version')}",
        f"Description: {d.get('description')}",
        f"License: {d.get('license')}",
    ])
    return [{"url": f"https://www.npmjs.com/package/{d.get('name') or name}", "text": text}]


_WIKI_FAILS = [0]


def wiki_pages(query, limit=2):
    if _WIKI_FAILS[0] >= 2:  # aus dem Pod nicht erreichbar -> überspringen
        return []
    out = []
    try:
        api = "https://en.wikipedia.org/w/api.php?" + urllib.parse.urlencode(
            {"action": "query", "list": "search", "srsearch": " ".join(_terms(query)[:10]),
             "format": "json", "srlimit": limit})
        data = http_get(api, as_json=True, headers={"User-Agent": WIKI_UA})
        for hit in data.get("query", {}).get("search", []):
            title = hit["title"]
            try:
                summ = http_get("https://en.wikipedia.org/api/rest_v1/page/summary/" +
                                urllib.parse.quote(title.replace(" ", "_")), as_json=True,
                                headers={"User-Agent": WIKI_UA})
                extract = summ.get("extract") or ""
                if extract:
                    out.append({"url": summ.get("content_urls", {}).get("desktop", {}).get("page")
                                or "https://en.wikipedia.org/wiki/" + urllib.parse.quote(title), "text": extract})
            except Exception as exc:
                log("wiki summary failed", title, repr(exc)[:60])
        _WIKI_FAILS[0] = 0
    except Exception as exc:
        _WIKI_FAILS[0] += 1
        log("wiki search failed", repr(exc)[:70])
    return out


def _search_phrase(query):
    """Natürliche Frage als Suchphrase — Keyword-Joins matchen sonst Marken (z.B. 'Capital')."""
    q = re.sub(r"\s+", " ", str(query)).strip().strip("?!.\"' ")
    return q[:220] if q else " ".join(_terms(query)[:10])


def _query_variants(query):
    """Bing mag kurze Keyword-Queries, andere Fragen funktionieren wörtlich besser."""
    raw = re.sub(r"\s+", " ", str(query)).strip().strip("?!.\"' ")
    toks = [t for t in _terms(query) if t.lower() not in GENERIC]
    short = " ".join(toks[:6])
    out = []
    for v in (raw, short):
        if v and v not in out:
            out.append(v)
    return out[:2]


def _bing_links(q, n=6):
    out = []
    try:
        html = http_get("https://www.bing.com/search?" + urllib.parse.urlencode({"q": q}))
        for block in re.split(r'<li class="b_algo"', html)[1:]:
            m = re.search(r'<h2[^>]*>\s*<a[^>]+href="(https?://[^"]+)"', block)
            if not m:
                continue
            u = _resolve_bing(html_lib_unescape(m.group(1)))
            if any(bad in u for bad in ("bing.com", "microsoft.com", "javascript:")):
                continue
            if u not in out:
                out.append(u)
            if len(out) >= n:
                break
    except Exception as exc:
        log("bing failed", repr(exc)[:80])
    return out


def search_links(query, n=6):
    """Keyless Websuche: beide Query-Varianten, Treffer vereinigt."""
    out = []
    for q in _query_variants(query):
        for u in _bing_links(q, n=n):
            if u not in out:
                out.append(u)
        if len(out) >= n:
            break
    return out[:n]


def snippet_pages(query, n=5):
    """Bing-Treffertext (Snippet) als kompakte Quelle — enthält oft den exakten Wert."""
    out = []
    html = ""
    for q in _query_variants(query):
        try:
            html = http_get("https://www.bing.com/search?" + urllib.parse.urlencode({"q": q}))
            if '<li class="b_algo"' in html:
                break
        except Exception as exc:
            log("snippet fetch failed", repr(exc)[:60])
    if not html:
        return out
    for block in re.split(r'<li class="b_algo"', html)[1:]:
        m = re.search(r'<h2[^>]*>\s*<a[^>]+href="(https?://[^"]+)"[^>]*>([\s\S]*?)</a>', block)
        if not m:
            continue
        u = _resolve_bing(html_lib_unescape(m.group(1)))
        if any(bad in u for bad in ("bing.com", "microsoft.com", "javascript:")):
            continue
        body = re.sub(r"<[^>]+>", " ", block)
        body = html_lib_unescape(re.sub(r"\s+", " ", body)).strip()
        body = re.sub(r"^data-id[^>]*>\s*", "", body)
        body = re.sub(r"^\S+\s+https?://\S+\s*[^A-Za-z0-9]*\s*", "", body)
        if len(body) < 40:
            continue
        out.append({"url": u, "text": body[:1200]})
        if len(out) >= n:
            break
    return out


def github_release(query):
    """GitHub-Releases: owner/repo direkt, sonst Suche nach dem plausibelsten Repo."""
    m = re.search(r"\b([A-Za-z0-9_.-]{2,40})/([A-Za-z0-9_.-]{2,40})\b", query)
    repo = None
    if m and "." not in m.group(1):
        repo = f"{m.group(1)}/{m.group(2)}"
    if not repo:
        name = _pkg_name(query)
        if not name:
            return []
        try:
            d = http_get("https://api.github.com/search/repositories?" +
                         urllib.parse.urlencode({"q": name, "sort": "stars", "per_page": 1}),
                         as_json=True)
            items = d.get("items") or []
            if items:
                repo = items[0]["full_name"]
        except Exception as exc:
            log("gh search failed", repr(exc)[:70])
    if not repo:
        return []
    try:
        rel = http_get(f"https://api.github.com/repos/{repo}/releases/latest", as_json=True)
    except Exception as exc:
        log("gh release failed", repo, repr(exc)[:60])
        return []
    text = "\n".join([
        f"Repository: {repo}",
        f"Latest release: {rel.get('tag_name')}",
        f"Name: {rel.get('name')}",
        f"Published: {rel.get('published_at')}",
        f"Notes: {(rel.get('body') or '')[:400]}",
    ])
    return [{"url": rel.get("html_url") or f"https://github.com/{repo}/releases", "text": text}]


def eol_page(query):
    """endoflife.date: aktuelle Versionen von Laufzeiten/Produkten (python, nodejs, ubuntu ...)."""
    q = query.lower()
    for alias, slug in (("python", "python"), ("node", "nodejs"), ("nodejs", "nodejs"),
                        ("ubuntu", "ubuntu"), ("postgres", "postgresql"), ("django", "django"),
                        ("react", "react"), ("java", "java"), ("go", "go"), ("php", "php")):
        if alias in q:
            try:
                d = http_get(f"https://endoflife.date/api/{slug}.json", as_json=True)
            except Exception as exc:
                log("eol failed", slug, repr(exc)[:60])
                return []
            cycles = d[:3] if isinstance(d, list) else []
            lines = [f"Product: {slug}"]
            for c in cycles:
                lines.append(f"Cycle: {c.get('cycle')} | latest: {c.get('latest')} | eol: {c.get('eol')}")
            return [{"url": f"https://endoflife.date/{slug}", "text": "\n".join(lines)}]
    return []


GENERIC = {"latest", "newest", "version", "versions", "release", "releases",
           "current", "stable", "new", "what", "which", "much", "many"}


def _relevant(text: str, query: str, min_hits: int = 2) -> bool:
    """Relevanzfilter: mindestens ein *spezifisches* Inhaltswort muss vorkommen."""
    toks = {t.lower() for t in _terms(query) if len(t) > 2}
    if not toks:
        return True
    low = (text or "").lower()
    specific = [t for t in toks if t not in GENERIC]
    hits_all = sum(1 for t in toks if t in low)
    hits_spec = sum(1 for t in specific if t in low)
    if specific:
        return hits_spec >= 1 or hits_all >= 3
    return hits_all >= min_hits


def _fetch_text(url):
    try:
        txt = html_to_text(http_get(url))
        return txt if len(txt) > 120 else ""
    except Exception as exc:
        log("fetch failed", url[:52], repr(exc)[:60])
        return ""


FIXTURES = Path(os.environ.get("MC4_FIXTURES", ""))


def _fixture_pages(query):
    if not FIXTURES or not FIXTURES.is_dir():
        return None
    key = re.sub(r"[^a-z0-9]+", "-", query.lower()).strip("-")[:60]
    f = FIXTURES / (key + ".json")
    if f.exists():
        try:
            return json.loads(f.read_text(encoding="utf-8"))
        except Exception as exc:
            log("fixture parse failed", repr(exc)[:60])
    return None


def gather(query):
    """Seiten sammeln: direkte Quellen zuerst, dann allgemeine Suche."""
    fx = _fixture_pages(query)
    if fx:
        log("fixture used:", len(fx), "pages")
        return fx
    pages = []
    def add(p):
        if p and len(p.get("text", "")) > 60:
            pages.append({"url": p["url"], "text": p["text"][:MAX_CHARS_PER_PAGE]})

    # 0) URL direkt in der Anfrage
    m = re.search(r"https?://\S+", query)
    if m:
        try:
            add({"url": m.group(0), "text": html_to_text(http_get(m.group(0)))})
        except Exception as exc:
            log("direct url failed", repr(exc)[:70])

    ql = query.lower()
    # 1) Registry-Quellen (präzise Werte: Versionen, Lizenzen)
    if any(k in ql for k in ("pypi", "pip", "python package", "python library")):
        pages.extend(pypi_page(query))
    if any(k in ql for k in ("npm", "node package", "nodejs", "node module")):
        pages.extend(npm_page(query))
    if not pages:
        pages.extend(pypi_page(query) if "package" in ql else [])
        pages.extend(npm_page(query) if "npm" in ql else [])

    # 1b) GitHub-Releases und endoflife.date (präzise Versionsdaten)
    if any(k in ql for k in ("latest", "newest", "release", "version", "current")):
        for prov in (eol_page, github_release):
            try:
                for pg in prov(query):
                    pages.append(pg)
            except Exception as exc:
                log("provider failed", prov.__name__, repr(exc)[:60])

    # 2) Such-Snippets (kompakt, oft mit exaktem Wert)
    for sp in snippet_pages(query, n=5):
        if len(pages) >= 3:
            break
        if _relevant(sp["text"], query):
            pages.append({"url": sp["url"], "text": sp["text"][:600]})

    # 3) Volltexte der Top-Treffer (parallel, dort steht der Wert im Fließtext)
    from concurrent.futures import ThreadPoolExecutor

    links = [u for u in search_links(query, n=4)
             if not any(p["url"] == u for p in pages)][:3]
    if links:
        with ThreadPoolExecutor(max_workers=3) as pool:
            for u, txt in zip(links, pool.map(lambda x: _fetch_text(x), links)):
                if txt and _relevant(txt, query):
                    pages.append({"url": u, "text": txt[:MAX_CHARS_PER_PAGE]})
                elif txt:
                    log("dropped (irrelevant):", u[:52])

    # 4) Wikipedia-Zusammenfassung als Lückenfüller
    for wp in wiki_pages(query):
        if len(pages) >= MAX_PAGES:
            break
        if any(p["url"] == wp["url"] for p in pages):
            continue
        pages.append(wp)

    # dedupe + begrenzen
    out, seen = [], set()
    for p in pages:
        if p["url"] in seen:
            continue
        seen.add(p["url"])
        out.append(p)
    return out[:MAX_PAGES]


# ---------------------------------------------------------------- rpc
def build_prompt(query, pages):
    blocks = "\n\n".join(f"### url: {p['url']}\n{p['text']}" for p in pages)
    if len(blocks) > MAX_CTX:
        blocks = blocks[:MAX_CTX]
    return f"{SYSTEM}\n\nRequest: {query}\n\nExcerpts:\n{blocks}\n\nJSON:"


def norm(s):
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


def parse_json(raw):
    m = re.search(r"\{[\s\S]*\}", raw or "")
    if not m:
        return {}
    try:
        d = json.loads(m.group(0))
        return d if isinstance(d, dict) else {}
    except Exception:
        return {}


def verify(answer, urls, pages):
    """Cite-or-Refuse: die Antwort muss wörtlich in einer zitierten Seite stehen."""
    na = norm(answer)
    if not na:
        return "", []
    by_url = {p["url"]: p["text"] for p in pages}
    keep = []
    for u in urls:
        u = str(u).strip()
        if u in by_url and na in norm(by_url[u]) and u not in keep:
            keep.append(u)
    if keep:
        return answer, keep[:2]
    for p in pages:  # Zitat-Reparatur
        if na in norm(p["text"]):
            return answer, [p["url"]]
    return "", []


def answer_query(query):
    pages = gather(query)
    if not pages:
        log("no pages for:", query[:70])
        return {"ok": True, "answer": "", "citations": [], "confidence": 0.0}
    if MODELS.get("heuristic"):
        ans, cites, conf = MODELS["vlm"].answer(query, pages)
        log("heuristic answer:", ans[:60], cites[:1])
        return {"ok": True, "answer": ans, "citations": cites, "confidence": conf}

    raw = MODELS["vlm"].ask(build_prompt(query, pages), max_new_tokens=180)
    log("raw:", (raw or "")[:200].replace("\n", " "))
    data = parse_json(raw)
    ans = str(data.get("answer", "") or "").strip().strip('"').strip()
    urls = data.get("urls") or data.get("citations") or []
    if not isinstance(urls, list):
        urls = []
    ans, cites = verify(ans, urls, pages)
    try:
        conf = max(0.0, min(1.0, float(data.get("confidence", 0.0))))
    except Exception:
        conf = 0.0
    return {"ok": True, "answer": ans, "citations": cites, "confidence": conf}


def handle(req):
    op = req.get("op")
    if op == "ping":
        return {"ok": True, "ready": MODELS["vlm"] is not None}
    if op == "status":
        return {"ok": True, "device": DEVICE, "fake": FAKE, "model": VLM_MODEL}
    if op == "query":
        return answer_query(str(req.get("query", "")))
    return {"ok": False, "error": f"unknown op {op!r}"}


def serve():
    if SOCK.exists():
        SOCK.unlink()
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(str(SOCK))
    srv.listen(8)
    log("listening on", str(SOCK))
    while True:
        conn, _ = srv.accept()
        try:
            conn.settimeout(120)
            data = b""
            while b"\n" not in data:
                chunk = conn.recv(65536)
                if not chunk:
                    break
                data += chunk
            if not data:
                continue
            req = json.loads(data.split(b"\n", 1)[0].decode("utf-8", "replace"))
            resp = handle(req)
            conn.sendall((json.dumps(resp, ensure_ascii=False) + "\n").encode())
        except Exception as exc:
            log("request error:", repr(exc))
            log(traceback.format_exc(limit=3))
            try:
                conn.sendall((json.dumps({"ok": False, "error": str(exc)}) + "\n").encode())
            except Exception:
                pass
        finally:
            conn.close()


def main():
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    PIDF.write_text(str(os.getpid()), encoding="utf-8")
    import faulthandler

    faulthandler.enable()
    log("starting; device=", DEVICE, "fake=", FAKE)
    load_models()
    serve()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
