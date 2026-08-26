"""Shared color palette + helpers for image-derived color matching.

The per-product color is estimated purely from the product photo's pixels
(never from its name/category text), so a text query like "black mouse"
can be checked against what the image actually looks like.
"""

import re

from PIL import Image

COLOR_PALETTE: dict[str, tuple[int, int, int]] = {
    "black": (25, 25, 25),
    "white": (245, 245, 245),
    "gray": (128, 128, 128),
    "silver": (192, 195, 198),
    "red": (190, 40, 40),
    "orange": (230, 126, 34),
    "yellow": (235, 200, 40),
    "green": (45, 130, 80),
    "blue": (50, 100, 190),
    "navy": (30, 45, 90),
    "purple": (120, 60, 150),
    "pink": (225, 150, 180),
    "brown": (120, 80, 50),
}


def nearest_color_name(rgb: tuple[float, float, float]) -> str:
    best_name = "gray"
    best_dist = float("inf")
    for name, ref in COLOR_PALETTE.items():
        dist = sum((a - b) ** 2 for a, b in zip(rgb, ref))
        if dist < best_dist:
            best_dist = dist
            best_name = name
    return best_name


def estimate_dominant_color(image: Image.Image) -> str:
    """Estimate a product's color by averaging pixels from its own photo."""
    w, h = image.size
    left, top = int(w * 0.25), int(h * 0.25)
    right, bottom = int(w * 0.75), int(h * 0.75)
    crop = image.crop((left, top, right, bottom)).resize((32, 32))

    pixels = list(crop.getdata())
    avg = tuple(sum(c[i] for c in pixels) / len(pixels) for i in range(3))
    return nearest_color_name(avg)


def extract_color_filter(text_query: str) -> str | None:
    lowered = text_query.lower()
    for name in COLOR_PALETTE:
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
