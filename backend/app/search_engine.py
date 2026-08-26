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

from . import vertex_ai
from .color_utils import COLOR_NAMES, extract_color_filter, extract_price_ceiling, extract_price_floor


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
        # Matches below this score are considered unrelated and hidden (see README thresholds).
        self.min_similarity = float(os.getenv("MIN_SIMILARITY", "0.75"))
        self.min_similarity = min(1.0, max(0.0, self.min_similarity))
        self.records = self._load_records()
        self.records_by_id = {str(r.get("product_id", "")): r for r in self.records}

        # "clip" (default, local, no cloud dependency) or "vertex_ai" (calls the
        # Vertex AI multimodalembedding model for both catalog and query embeddings,
        # while still doing the nearest-neighbor search locally).
        self.embedding_backend = os.getenv("EMBEDDING_BACKEND", "clip").strip().lower()

        if self.use_vertex_vector:
            self._init_vertex_search()
        else:
            self.embeddings = self._load_embeddings()
            self._normalize_catalog_embeddings()
            if self.embedding_backend == "vertex_ai":
                self.vertex_embed_project = os.getenv("VERTEX_PROJECT_ID", "").strip()
                self.vertex_embed_region = os.getenv("VERTEX_REGION", "us-central1").strip()
                if not self.vertex_embed_project:
                    raise ValueError(
                        "VERTEX_PROJECT_ID is required when EMBEDDING_BACKEND=vertex_ai"
                    )
            else:
                self.model = SentenceTransformer("clip-ViT-B-32")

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

    def _embed_text_vertex(self, text: str) -> np.ndarray:
        result = self.vertex_embedding_model.get_embeddings(contextual_text=text)
        vector = np.array(result.text_embedding, dtype=np.float32)
        norm = np.linalg.norm(vector)
        if norm <= 1e-12:
            return vector
        return vector / norm

    def _build_color_bank(self, noun: str, embed_fn) -> dict[str, np.ndarray]:
        # Grounding the color word with the actual product noun (e.g. "a white
        # mouse" instead of "a white item") makes CLIP/Vertex zero-shot color
        # classification far more accurate.
        return {name: embed_fn(f"a {name} {noun}") for name in COLOR_NAMES}

    def _predict_color_name(self, vector: np.ndarray, color_bank: dict[str, np.ndarray]) -> str:
        norm = np.linalg.norm(vector)
        unit_vector = vector / norm if norm > 1e-12 else vector
        best_name = "unknown"
        best_score = float("-inf")
        for name, text_vec in color_bank.items():
            score = float(unit_vector @ text_vec)
            if score > best_score:
                best_score = score
                best_name = name
        return best_name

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
        if self.embedding_backend == "vertex_ai":
            raw_vector = vertex_ai.get_image_embedding(
                image_bytes, project=self.vertex_embed_project, location=self.vertex_embed_region
            )
            vector = np.array(raw_vector, dtype=np.float32)
        else:
            image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
            vector = self.model.encode([image], convert_to_numpy=True)[0]
        norm = np.linalg.norm(vector)
        if norm <= 1e-12:
            return vector
        return vector / norm

    def _embed_text(self, text_query: str) -> np.ndarray:
        if self.embedding_backend == "vertex_ai":
            raw_vector = vertex_ai.get_text_embedding(
                text_query, project=self.vertex_embed_project, location=self.vertex_embed_region
            )
            vector = np.array(raw_vector, dtype=np.float32)
        else:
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

    def _has_structured_filter(self, text_query: str) -> bool:
        return (
            extract_color_filter(text_query) is not None
            or extract_price_ceiling(text_query) is not None
            or extract_price_floor(text_query) is not None
        )

    def _apply_attribute_filters(
        self,
        matches: list[dict[str, Any]],
        text_query: str,
        candidate_vectors: dict[str, np.ndarray],
        color_bank: dict[str, np.ndarray] | None,
    ) -> tuple[list[dict[str, Any]], str | None, float | None, float | None, bool]:
        """Strictly filter by color/price mentioned in text_query, if any.

        Color is matched by comparing each candidate's own embedding vector
        (looked up in candidate_vectors) against color_bank -- text phrases
        embedded fresh for this request, grounded in the actual product noun
        (e.g. "a white mouse") -- never a precomputed/cached per-product
        attribute. Unlike a soft nudge, there is no fallback here: if nothing
        matches the requested color, none are returned.
        """
        color_filter = extract_color_filter(text_query)
        max_price = extract_price_ceiling(text_query)
        min_price = extract_price_floor(text_query)

        filtered = matches
        no_color_match = False

        if color_filter is not None:
            color_matched = []
            for m in filtered:
                vector = candidate_vectors.get(m.get("product_id", ""))
                if vector is None or color_bank is None:
                    continue
                predicted = self._predict_color_name(vector, color_bank)
                m["color"] = predicted
                if predicted == color_filter:
                    color_matched.append(m)
            filtered = color_matched
            no_color_match = len(filtered) == 0

        if max_price is not None:
            filtered = [m for m in filtered if m.get("price", 0) <= max_price]

        if min_price is not None:
            filtered = [m for m in filtered if m.get("price", 0) >= min_price]

        return filtered, color_filter, max_price, min_price, no_color_match

    def _search_vertex(
        self,
        image_bytes: bytes,
        text_query: str,
        top_k: int,
    ) -> tuple[int, list[dict[str, Any]], int, str | None, float | None, float | None, bool]:
        clean_query = text_query.strip()
        # A recognized color/price filter is applied explicitly below, so avoid
        # letting it also skew the embedding via text blending.
        contextual_text = "" if self._has_structured_filter(clean_query) else clean_query
        vertex_image = VertexImage(image_bytes=image_bytes)

        if contextual_text:
            embedding_result = self.vertex_embedding_model.get_embeddings(
                image=vertex_image,
                contextual_text=contextual_text,
            )
        else:
            embedding_result = self.vertex_embedding_model.get_embeddings(image=vertex_image)

        query_vec = embedding_result.image_embedding

        # Pull a larger neighbor pool than top_k so the color/price filter has
        # enough same-category candidates to check, not just the raw top hits.
        # return_full_datapoint also gives us each neighbor's own embedding,
        # needed to check its color at query time.
        neighbor_pool_size = min(200, max(top_k * 5, 50))
        neighbors = self.vertex_index_endpoint.find_neighbors(
            deployed_index_id=self.vertex_deployed_index_id,
            queries=[query_vec],
            num_neighbors=neighbor_pool_size,
            return_full_datapoint=True,
        )

        results: list[dict[str, Any]] = []
        candidate_vectors: dict[str, np.ndarray] = {}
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

            feature_vector = getattr(neighbor, "feature_vector", None)
            if feature_vector:
                candidate_vectors[item_id] = np.array(feature_vector, dtype=np.float32)

        # Neighbors are already returned in best-first order by the index.
        anchor_category = None
        if results and results[0]["similarity"] >= self.min_similarity:
            anchor_category = results[0].get("category")

        candidates = [
            r for r in results
            if r["similarity"] >= self.min_similarity
            and (anchor_category is None or r.get("category") == anchor_category)
        ]

        color_bank = None
        if extract_color_filter(text_query) is not None:
            noun = (anchor_category or "product").lower()
            color_bank = self._build_color_bank(noun, self._embed_text_vertex)

        filtered, applied_color, applied_max_price, applied_min_price, no_color_match = (
            self._apply_attribute_filters(candidates, text_query, candidate_vectors, color_bank)
        )

        top_k = max(1, top_k)
        matches = filtered[:top_k]
        excluded_count = len(candidates) - len(matches)

        return (
            int(len(query_vec)),
            matches,
            excluded_count,
            applied_color,
            applied_max_price,
            applied_min_price,
            no_color_match,
        )

    def search(
        self,
        image_bytes: bytes,
        text_query: str = "",
        top_k: int = 10,
    ) -> tuple[int, list[dict[str, Any]], int, str | None, float | None, float | None, bool]:
        if self.use_vertex_vector:
            return self._search_vertex(
                image_bytes=image_bytes,
                text_query=text_query,
                top_k=top_k,
            )

        # A recognized color/price filter is applied explicitly below, so avoid
        # letting it also skew the embedding via text blending.
        embedding_text_query = "" if self._has_structured_filter(text_query) else text_query
        query_vec = self._build_query_embedding(image_bytes=image_bytes, text_query=embedding_text_query)
        similarities = self.embeddings @ query_vec

        top_k = max(1, min(top_k, len(self.records)))
        ranked_indices = np.argsort(-similarities)

        # Anchor on the single best match's category so visually-similar but
        # different-category items (e.g. a keyboard in a mouse search) don't leak in.
        anchor_category = None
        if len(ranked_indices) > 0 and float(similarities[ranked_indices[0]]) >= self.min_similarity:
            anchor_category = self.records[ranked_indices[0]].get("category")

        # Build the full pool of same-category, above-threshold matches (not
        # just the first top_k) so the color/price filter can check qualifying
        # items further down the visual ranking, not only a small window.
        # Each candidate's own catalog embedding is kept so its color can be
        # checked at query time via _predict_color_name, not a cached attribute.
        candidates: list[dict[str, Any]] = []
        candidate_vectors: dict[str, np.ndarray] = {}
        for idx in ranked_indices:
            score = float(round(float(similarities[idx]), 4))
            if score < self.min_similarity:
                continue
            rec_category = self.records[idx].get("category")
            if anchor_category is not None and rec_category != anchor_category:
                continue
            rec = dict(self.records[idx])
            rec["similarity"] = score
            candidates.append(rec)
            candidate_vectors[rec["product_id"]] = self.embeddings[idx]

        color_bank = None
        if extract_color_filter(text_query) is not None:
            noun = (anchor_category or "product").lower()
            color_bank = self._build_color_bank(noun, self._embed_text)

        filtered, applied_color, applied_max_price, applied_min_price, no_color_match = (
            self._apply_attribute_filters(candidates, text_query, candidate_vectors, color_bank)
        )

        matches = filtered[:top_k]
        excluded_count = len(candidates) - len(matches)

        return (
            int(query_vec.shape[0]),
            matches,
            excluded_count,
            applied_color,
            applied_max_price,
            applied_min_price,
            no_color_match,
        )

