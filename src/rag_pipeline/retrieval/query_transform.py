"""Query transformation, fuzzy/alias domain routing, and optional semantic routing."""

import difflib
import math
import re
from typing import Callable

DOMAIN_ALIASES: dict[str, tuple[str, ...]] = {
    "Aventro Motors": (
        r"\baventro\s+motors\b",
        r"\baventro\b",
        r"\baventro\s+edge\b",
    ),
    "Cendara University": (
        r"\bcendara\s+university\b",
        r"\bcendara\b",
    ),
    "CloudWay-24": (
        r"\bcloudway[- ]?24\b",
        r"\bcloudway\b",
        r"\bskypoints\b",
    ),
    "Velvera Technologies": (
        r"\bvelvera\s+technologies\b",
        r"\bvelvera\b",
        r"\bvelveraos\b",
        r"\bvelvera\s+(one|pad|nexus|buds|watch)\b",
        r"\bneuralcore\b",
    ),
    "ZX Bank": (
        r"\bzx\s*bank\b",
        r"\bzx\s+bank\s+asia\b",
        r"\bask\s+zia\b",
    ),
}

FUZZY_DOMAIN_KEYWORDS: dict[str, str] = {
    "aventro": "Aventro Motors",
    "cendara": "Cendara University",
    "cloudway": "CloudWay-24",
    "velvera": "Velvera Technologies",
    "zxbank": "ZX Bank",
}

DOMAIN_DESCRIPTIONS: dict[str, str] = {
    "Aventro Motors": "Automotive vehicles, EV specifications, service manuals, and safety protocols.",
    "Cendara University": "Academic programs, course catalogs, admissions, financial aid, and campus policies.",
    "CloudWay-24": "Cloud SaaS services, API docs, deployment guides, SLAs, and SkyPoints.",
    "Velvera Technologies": "Consumer electronics, VelveraOS, smartphones, tablets, audio devices, and warranties.",
    "ZX Bank": "Retail and business banking, loans, fixed deposits, ATMs, branches, NetBanking, and Zia.",
}


def rewrite_query(query: str) -> str:
    """Normalize a user query before retrieval."""
    return query.strip()


def detect_domain(query: str, fuzzy_cutoff: float = 0.85) -> str | None:
    """Conservatively detect a single target domain from the query.

    Uses exact regex aliases (including product/app names) plus fuzzy token
    matching for minor typos (e.g., 'Velvere' -> 'Velvera Technologies').
    Returns None when zero or multiple organizations match.
    """
    matched: set[str] = set()
    for canonical, patterns in DOMAIN_ALIASES.items():
        if any(re.search(pattern, query, flags=re.IGNORECASE) for pattern in patterns):
            matched.add(canonical)

    if not matched:
        tokens = re.findall(r"[a-z0-9]+", query.lower())
        vocab = list(FUZZY_DOMAIN_KEYWORDS.keys())
        for token in tokens:
            if len(token) < 5:
                continue
            close = difflib.get_close_matches(token, vocab, n=1, cutoff=fuzzy_cutoff)
            if close:
                matched.add(FUZZY_DOMAIN_KEYWORDS[close[0]])

    if len(matched) == 1:
        return next(iter(matched))
    return None


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


class SemanticDomainRouter:
    """Optional embedding-based domain router using cosine similarity to domain profiles."""

    def __init__(
        self,
        embed_fn: Callable[[str], list[float]],
        threshold: float = 0.35,
        margin: float = 0.05,
    ) -> None:
        self.embed_fn = embed_fn
        self.threshold = threshold
        self.margin = margin
        self._domain_vectors = {
            domain: embed_fn(f"{domain}: {desc}")
            for domain, desc in DOMAIN_DESCRIPTIONS.items()
        }

    def route(self, query: str) -> str | None:
        """Return a domain if explicit match succeeds or top embedding match is confident."""
        explicit = detect_domain(query)
        if explicit is not None:
            return explicit

        q_vec = self.embed_fn(query)
        scored = sorted(
            (
                (domain, _cosine_similarity(q_vec, vec))
                for domain, vec in self._domain_vectors.items()
            ),
            key=lambda item: item[1],
            reverse=True,
        )
        if not scored:
            return None
        top_domain, top_score = scored[0]
        second_score = scored[1][1] if len(scored) > 1 else 0.0
        if top_score >= self.threshold and (top_score - second_score) >= self.margin:
            return top_domain
        return None
