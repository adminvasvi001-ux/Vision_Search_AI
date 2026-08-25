import io
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from google.cloud import storage
from sentence_transformers import SentenceTransformer


class ImageSearchEngine:
    def __init__(self, data_dir: Path):
        self.data_dir = data_dir
        self._ensure_index_files()

        cache_root = Path(os.getenv("MODEL_CACHE_DIR", "/tmp/staples_vision_cache"))
        huggingface_cache = cache_root / "huggingface"
        sentence_cache = cache_root / "sentence_transformers"

        huggingface_cache.mkdir(parents=True, exist_ok=True)
        sentence_cache.mkdir(parents=True, exist_ok=True)

        os.environ["HF_HOME"] = str(huggingface_cache)
        os.environ["HUGGINGFACE_HUB_CACHE"] = str(huggingface_cache / "hub")
        os.environ["SENTENCE_TRANSFORMERS_HOME"] = str(sentence_cache)

        self.model = SentenceTransformer("clip-ViT-B-32")
        self.embeddings = self._load_embeddings()
        self.records = self._load_records()
        self._normalize_catalog_embeddings()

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

    def search(self, image_bytes: bytes, top_k: int = 10) -> tuple[int, list[dict[str, Any]]]:
        query_vec = self._embed_image(image_bytes)
        similarities = self.embeddings @ query_vec

        top_k = max(1, min(top_k, len(self.records)))
        top_indices = np.argsort(-similarities)[:top_k]

        matches: list[dict[str, Any]] = []
        for idx in top_indices:
            rec = dict(self.records[idx])
            rec["similarity"] = float(round(float(similarities[idx]), 4))
            matches.append(rec)

        return int(query_vec.shape[0]), matches
