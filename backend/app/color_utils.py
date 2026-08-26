"""Color-word/price parsing for search queries.

Color matching itself is done in search_engine.py by comparing each
candidate's own embedding vector against embedded color phrases (zero-shot,
via the same CLIP/Vertex model used for the visual search) -- never from a
precomputed/cached per-product attribute. This module only extracts which
color/price the user asked for from their free-text query.
"""

import re

COLOR_NAMES: list[str] = [
    "black",
    "white",
    "gray",
    "silver",
    "red",
    "orange",
    "yellow",
    "green",
    "blue",
    "navy",
    "purple",
    "pink",
    "brown",
]


def extract_color_filter(text_query: str) -> str | None:
    lowered = text_query.lower()
    for name in COLOR_NAMES:
        if re.search(rf"\b{name}\b", lowered):
            return name
    return None


_PRICE_CEILING_PATTERN = re.compile(
    r"(?:under|below|less than|cheaper than|at most|<=?)\s*\$?\s*(\d+(?:\.\d+)?)",
    re.IGNORECASE,
)

_PRICE_FLOOR_PATTERN = re.compile(
    r"(?:above|over|more than|greater than|pricier than|at least|>=?)\s*\$?\s*(\d+(?:\.\d+)?)",
    re.IGNORECASE,
)


def extract_price_ceiling(text_query: str) -> float | None:
    match = _PRICE_CEILING_PATTERN.search(text_query)
    if not match:
        return None
    try:
        return float(match.group(1))
    except ValueError:
        return None


def extract_price_floor(text_query: str) -> float | None:
    match = _PRICE_FLOOR_PATTERN.search(text_query)
    if not match:
        return None
    try:
        return float(match.group(1))
    except ValueError:
        return None

