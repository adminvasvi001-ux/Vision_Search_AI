import io
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from google.cloud import aiplatform
from google.cloud import storage
from sentence_transformers import SentenceTransformer
import vertexai
from vertexai.vision_models import Image as VertexImage
from vertexai.vision_models import MultiModalEmbeddingModel


class ImageSearchEngine:
    def __init__(self, data_dir: Path):
        self.data_dir = data_dir
        self.use_vertex_vector = os.getenv("USE_VERTEX_VECTOR", "false").strip().lower() == "true"

        if self.use_vertex_vector:
            self._ensure_records_file()
        else:
            self._ensure_index_files()

        cache_root = Path(os.getenv("MODEL_CACHE_DIR", "/tmp/staples_vision_cache"))
        huggingface_cache = cache_root / "huggingface"
        sentence_cache = cache_root / "sentence_transformers"

        huggingface_cache.mkdir(parents=True, exist_ok=True)
        sentence_cache.mkdir(parents=True, exist_ok=True)

        os.environ["HF_HOME"] = str(huggingface_cache)
        os.environ["HUGGINGFACE_HUB_CACHE"] = str(huggingface_cache / "hub")
        os.environ["SENTENCE_TRANSFORMERS_HOME"] = str(sentence_cache)

        self.text_query_weight = float(os.getenv("TEXT_QUERY_WEIGHT", "0.3"))
        self.text_query_weight = min(0.9, max(0.0, self.text_query_weight))
        self.records = self._load_records()
        self.records_by_id = {str(r.get("product_id", "")): r for r in self.records}

        if self.use_vertex_vector:
            self._init_vertex_search()
        else:
            self.model = SentenceTransformer("clip-ViT-B-32")
            self.embeddings = self._load_embeddings()
            self._normalize_catalog_embeddings()

    def _vertex_resource_name(self, resource_type: str, resource_id: str) -> str:
        if resource_id.startswith("projects/"):
            return resource_id
        return (
            f"projects/{self.vertex_project_id}/locations/{self.vertex_region}/"
            f"{resource_type}/{resource_id}"
        )

    def _init_vertex_search(self) -> None:
        self.vertex_project_id = os.getenv("VERTEX_PROJECT_ID", "").strip()
        self.vertex_region = os.getenv("VERTEX_REGION", "us-central1").strip()
        endpoint_id = os.getenv("VERTEX_INDEX_ENDPOINT_ID", "").strip()
        self.vertex_deployed_index_id = os.getenv("VERTEX_DEPLOYED_INDEX_ID", "").strip()
        embedding_model_name = os.getenv("VERTEX_EMBEDDING_MODEL", "multimodalembedding@001").strip()

        if not self.vertex_project_id:
            raise ValueError("VERTEX_PROJECT_ID is required when USE_VERTEX_VECTOR=true")
        if not endpoint_id:
            raise ValueError("VERTEX_INDEX_ENDPOINT_ID is required when USE_VERTEX_VECTOR=true")
        if not self.vertex_deployed_index_id:
            raise ValueError("VERTEX_DEPLOYED_INDEX_ID is required when USE_VERTEX_VECTOR=true")

        vertexai.init(project=self.vertex_project_id, location=self.vertex_region)
        aiplatform.init(project=self.vertex_project_id, location=self.vertex_region)

        endpoint_name = self._vertex_resource_name("indexEndpoints", endpoint_id)
        self.vertex_index_endpoint = aiplatform.MatchingEngineIndexEndpoint(
            index_endpoint_name=endpoint_name
        )
        self.vertex_embedding_model = MultiModalEmbeddingModel.from_pretrained(embedding_model_name)

    def _ensure_records_file(self) -> None:
        records_file = self.data_dir / "catalog_records.json"
        if records_file.exists():
            return

        gcs_bucket = os.getenv("GCS_INDEX_BUCKET", "").strip()
        if not gcs_bucket:
            return

        gcs_prefix = os.getenv("GCS_INDEX_PREFIX", "").strip().strip("/")
        records_blob = os.getenv("GCS_RECORDS_BLOB", "catalog_records.json").strip()

        self.data_dir.mkdir(parents=True, exist_ok=True)
        client = storage.Client()
        bucket = client.bucket(gcs_bucket)
        records_path = f"{gcs_prefix}/{records_blob}" if gcs_prefix else records_blob
        bucket.blob(records_path).download_to_filename(str(records_file))

    def _ensure_index_files(self) -> None:
        embeddings_file = self.data_dir / "catalog_embeddings.npy"
        records_file = self.data_dir / "catalog_records.json"

        if embeddings_file.exists() and records_file.exists():
            return

        gcs_bucket = os.getenv("GCS_INDEX_BUCKET", "").strip()
        if not gcs_bucket:
            return

        gcs_prefix = os.getenv("GCS_INDEX_PREFIX", "").strip().strip("/")
        embeddings_blob = os.getenv("GCS_EMBEDDINGS_BLOB", "catalog_embeddings.npy").strip()
        records_blob = os.getenv("GCS_RECORDS_BLOB", "catalog_records.json").strip()

        self.data_dir.mkdir(parents=True, exist_ok=True)
        client = storage.Client()
        bucket = client.bucket(gcs_bucket)

        embeddings_path = f"{gcs_prefix}/{embeddings_blob}" if gcs_prefix else embeddings_blob
        records_path = f"{gcs_prefix}/{records_blob}" if gcs_prefix else records_blob

        bucket.blob(embeddings_path).download_to_filename(str(embeddings_file))
        bucket.blob(records_path).download_to_filename(str(records_file))

    def _load_embeddings(self) -> np.ndarray:
        file_path = self.data_dir / "catalog_embeddings.npy"
        if not file_path.exists():
            raise FileNotFoundError(
                f"Missing embeddings file: {file_path}. Run scripts/index_catalog.py first."
            )
        return np.load(file_path)

    def _load_records(self) -> list[dict[str, Any]]:
        file_path = self.data_dir / "catalog_records.json"
        if not file_path.exists():
            raise FileNotFoundError(
                f"Missing records file: {file_path}. Run scripts/index_catalog.py first."
            )
        with open(file_path, "r", encoding="utf-8") as f:
            return json.load(f)

    def _normalize_catalog_embeddings(self) -> None:
        norms = np.linalg.norm(self.embeddings, axis=1, keepdims=True)
        norms = np.maximum(norms, 1e-12)
        self.embeddings = self.embeddings / norms

    def _embed_image(self, image_bytes: bytes) -> np.ndarray:
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        vector = self.model.encode([image], convert_to_numpy=True)[0]
        norm = np.linalg.norm(vector)
        if norm <= 1e-12:
            return vector
        return vector / norm

    def _embed_text(self, text_query: str) -> np.ndarray:
        vector = self.model.encode([text_query], convert_to_numpy=True)[0]
        norm = np.linalg.norm(vector)
        if norm <= 1e-12:
            return vector
        return vector / norm

    def _build_query_embedding(self, image_bytes: bytes, text_query: str) -> np.ndarray:
        image_vec = self._embed_image(image_bytes)
        clean_query = text_query.strip()
        if not clean_query:
            return image_vec

        text_vec = self._embed_text(clean_query)
        image_weight = 1.0 - self.text_query_weight
        fused_vec = (image_weight * image_vec) + (self.text_query_weight * text_vec)
        norm = np.linalg.norm(fused_vec)
        if norm <= 1e-12:
            return image_vec
        return fused_vec / norm

    def _to_similarity_score(self, value: float) -> float:
        # DOT_PRODUCT or cosine-like scores are usually in [-1, 1].
        if -1.0 <= value <= 1.0:
            return float(round(value, 4))

        # Distances can be large positive values; convert to 0..1 style confidence.
        converted = 1.0 / (1.0 + max(value, 0.0))
        return float(round(converted, 4))

    def _search_vertex(
        self,
        image_bytes: bytes,
        text_query: str,
        top_k: int,
    ) -> tuple[int, list[dict[str, Any]]]:
        clean_query = text_query.strip()
        vertex_image = VertexImage(image_bytes=image_bytes)

        if clean_query:
            embedding_result = self.vertex_embedding_model.get_embeddings(
                image=vertex_image,
                contextual_text=clean_query,
            )
        else:
            embedding_result = self.vertex_embedding_model.get_embeddings(image=vertex_image)

        query_vec = embedding_result.image_embedding

        neighbors = self.vertex_index_endpoint.find_neighbors(
            deployed_index_id=self.vertex_deployed_index_id,
            queries=[query_vec],
            num_neighbors=top_k,
        )

        results: list[dict[str, Any]] = []
        first_query_neighbors = neighbors[0] if neighbors else []
        for neighbor in first_query_neighbors:
            item_id = str(getattr(neighbor, "id", ""))
            distance_val = getattr(neighbor, "distance", None)
            if distance_val is None:
                distance_val = getattr(neighbor, "score", 0.0)

            rec = dict(self.records_by_id.get(item_id, {}))
            if not rec:
                rec = {
                    "product_id": item_id,
                    "name": item_id,
                    "image_url": "",
                    "price": 0.0,
                    "category": "Unknown",
                }

            rec["similarity"] = self._to_similarity_score(float(distance_val))
            results.append(rec)

        return int(len(query_vec)), results

    def search(
        self,
        image_bytes: bytes,
        text_query: str = "",
        top_k: int = 10,
    ) -> tuple[int, list[dict[str, Any]]]:
        if self.use_vertex_vector:
            return self._search_vertex(
                image_bytes=image_bytes,
                text_query=text_query,
                top_k=top_k,
            )

        query_vec = self._build_query_embedding(image_bytes=image_bytes, text_query=text_query)
        similarities = self.embeddings @ query_vec

        top_k = max(1, min(top_k, len(self.records)))
        top_indices = np.argsort(-similarities)[:top_k]

        matches: list[dict[str, Any]] = []
        for idx in top_indices:
            rec = dict(self.records[idx])
            rec["similarity"] = float(round(float(similarities[idx]), 4))
            matches.append(rec)

        return int(query_vec.shape[0]), matches
