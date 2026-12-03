"""Gene annotations used by the paper prompt (STRING interactome + gene summary).

Both sources are public and reachable from the analysis box:

* ``https://string-db.org/api/tsv/network`` -> protein association edges
  (we keep the top 20 partners per gene, score >= 0.700 preferred, 0.400 floor,
  exactly as described in Table M.3 of the paper).
* ``https://mygene.info/v3/query`` -> one-sentence ``Gene description:``.

Results are cached in a single JSON file so a reproduction run touches the
network at most once per gene.
"""

from __future__ import annotations

import json
import os
import urllib.parse
import urllib.request

STRING_API = "https://string-db.org/api/tsv/network"
MYGENE_API = "https://mygene.info/v3/query"

DEFAULT_CACHE = "data/annotations.json"


def _get(url: str, timeout: float = 30.0) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": "cellgemma-repro/0.1"})
    with urllib.request.urlopen(req, timeout=timeout) as fh:
        return fh.read().decode("utf-8", errors="replace")


def string_partners(gene: str, species: int = 9606, limit: int = 60) -> list[tuple[str, float]]:
    """Return [(partner, score)] sorted by score desc (STRING 'network' endpoint)."""
    q = urllib.parse.urlencode({"identifiers": gene, "species": species, "limit": limit})
    text = _get(f"{STRING_API}?{q}")
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if len(lines) < 2:
        return []
    header = lines[0].split("\t")
    try:
        ia = header.index("preferredName_A")
        ib = header.index("preferredName_B")
        isc = header.index("score")
    except ValueError:
        return []
    out: dict[str, float] = {}
    for ln in lines[1:]:
        parts = ln.split("\t")
        if len(parts) <= max(ia, ib, isc):
            continue
        a, b, s = parts[ia], parts[ib], parts[isc]
        other = b if a.upper() == gene.upper() else a
        try:
            sc = float(s)
        except ValueError:
            continue
        out[other] = max(out.get(other, 0.0), sc)
    return sorted(out.items(), key=lambda kv: -kv[1])


def kg_sentences(gene: str, top_k: int = 20) -> list[str]:
    """Serialise STRING partners as ``A functional B`` triples (paper Table M.3)."""
    partners = string_partners(gene)
    strong = [(p, s) for p, s in partners if s >= 0.700][:top_k]
    if len(strong) < top_k:
        weak = [(p, s) for p, s in partners if 0.400 <= s < 0.700]
        strong += weak[: top_k - len(strong)]
    return [f"{gene} functional {p}" for p, _ in strong]


def gene_description(gene: str) -> str:
    q = urllib.parse.urlencode(
        {"q": f"symbol:{gene}", "species": "human", "fields": "summary,name", "size": 1}
    )
    try:
        payload = json.loads(_get(f"{MYGENE_API}?{q}"))
        hit = (payload.get("hits") or [{}])[0]
        return (hit.get("summary") or hit.get("name") or "").strip()
    except Exception:  # noqa: BLE001 - a missing summary must not break a run
        return ""


def load_cache(path: str) -> dict:
    if path and os.path.exists(path):
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    return {}


def save_cache(path: str, cache: dict) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(cache, fh, ensure_ascii=False, indent=1)


def annotate(gene: str, cache: dict, cache_path: str | None = None) -> dict:
    """Return {"kg": [...], "description": "..."} for one gene, memoised."""
    key = gene.upper()
    if key in cache:
        return cache[key]
    entry = {"kg": kg_sentences(key), "description": gene_description(key)}
    cache[key] = entry
    if cache_path:
        save_cache(cache_path, cache)
    return entry
