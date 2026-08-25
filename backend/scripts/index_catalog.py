import io
import json
import csv
import os
from pathlib import Path

import numpy as np
import requests
from PIL import Image
from google.cloud import storage
from sentence_transformers import SentenceTransformer


def load_image_from_url(url: str) -> Image.Image:
    if url.startswith("gs://"):
        return load_image_from_gcs(url)

    response = requests.get(url, timeout=20, stream=True)
    response.raise_for_status()
    return Image.open(response.raw).convert("RGB")


def load_image_from_gcs(gcs_url: str) -> Image.Image:
    path = gcs_url.removeprefix("gs://")
    bucket_name, blob_name = path.split("/", 1)

    client = storage.Client()
    bucket = client.bucket(bucket_name)
    blob = bucket.blob(blob_name)
    image_bytes = blob.download_as_bytes()
    return Image.open(io.BytesIO(image_bytes)).convert("RGB")


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    data_dir = root / "data"
    workspace_cache = root / ".cache" / "huggingface"
    workspace_cache.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(workspace_cache)
    os.environ["HUGGINGFACE_HUB_CACHE"] = str(workspace_cache / "hub")
    os.environ["SENTENCE_TRANSFORMERS_HOME"] = str(root / ".cache" / "sentence_transformers")

    catalog_csv = data_dir / "catalog.csv"

    if not catalog_csv.exists():
        raise FileNotFoundError(f"Catalog not found: {catalog_csv}")

    required = {"product_id", "name", "image_url", "price", "category"}

    with open(catalog_csv, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError("Catalog CSV is empty or missing headers.")

        missing = required - set(reader.fieldnames)
        if missing:
            raise ValueError(f"Missing required columns: {sorted(missing)}")

        rows = list(reader)

    if not rows:
        raise ValueError("Catalog CSV has no product rows.")

    model = SentenceTransformer("clip-ViT-B-32")

    records: list[dict] = []
    images: list[Image.Image] = []

    for row in rows:
        try:
            image = load_image_from_url(str(row["image_url"]))
            images.append(image)
            records.append(
                {
                    "product_id": str(row["product_id"]),
                    "name": str(row["name"]),
                    "image_url": str(row["image_url"]),
                    "price": float(row["price"]),
                    "category": str(row["category"]),
                }
            )
        except Exception as exc:
            print(f"Skipping {row.get('product_id', 'unknown')}: {exc}")

    if not images:
        raise RuntimeError("No valid product images found. Cannot build index.")

    embeddings = model.encode(images, convert_to_numpy=True)

    out_embeddings = data_dir / "catalog_embeddings.npy"
    out_records = data_dir / "catalog_records.json"

    np.save(out_embeddings, embeddings)
    with open(out_records, "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2)

    print(f"Saved {len(records)} records to {out_records}")
    print(f"Saved embeddings shape {embeddings.shape} to {out_embeddings}")


if __name__ == "__main__":
    main()
