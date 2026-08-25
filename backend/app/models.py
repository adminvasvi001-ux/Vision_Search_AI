from pydantic import BaseModel


class ProductMatch(BaseModel):
    product_id: str
    name: str
    image_url: str
    price: float
    category: str
    similarity: float


class SearchResponse(BaseModel):
    query_embedding_dim: int
    matches: list[ProductMatch]
