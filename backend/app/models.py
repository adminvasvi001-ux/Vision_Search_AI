from pydantic import BaseModel


class ProductMatch(BaseModel):
    product_id: str
    name: str
    image_url: str
    price: float
    category: str
    similarity: float
    color: str = ""


class SearchResponse(BaseModel):
    query_embedding_dim: int
    matches: list[ProductMatch]
    excluded_count: int = 0
    applied_color_filter: str | None = None
    applied_max_price: float | None = None
    applied_min_price: float | None = None
    no_color_match: bool = False
