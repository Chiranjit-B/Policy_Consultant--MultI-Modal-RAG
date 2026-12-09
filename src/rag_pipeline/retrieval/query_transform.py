"""Query transformation and conservative domain routing."""

import re

DOMAIN_ALIASES: dict[str, tuple[str, ...]] = {
    "Aventro Motors": (r"\baventro\s+motors\b", r"\baventro\b"),
    "Cendara University": (r"\bcendara\s+university\b", r"\bcendara\b"),
    "CloudWay-24": (r"\bcloudway[- ]?24\b", r"\bcloudway\b"),
    "Velvera Technologies": (r"\bvelvera\s+technologies\b", r"\bvelvera\b"),
    "ZX Bank": (r"\bzx\s*bank\b",),
}


def rewrite_query(query: str) -> str:
    """Normalize a user query before retrieval."""
    return query.strip()


def detect_domain(query: str) -> str | None:
    """Conservatively detect a single target domain from the query.

    Returns the canonical domain name only when exactly one organization is
    explicitly mentioned. Returns None when zero or multiple organizations match
    so comparative and general queries fall back to global search.
    """
    matched: list[str] = []
    for canonical, patterns in DOMAIN_ALIASES.items():
        if any(re.search(pattern, query, flags=re.IGNORECASE) for pattern in patterns):
            matched.append(canonical)

    if len(matched) == 1:
        return matched[0]
    return None
