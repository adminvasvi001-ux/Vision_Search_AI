"""Import real product photos from source folders into the local catalog.

Copies (and normalizes to .jpg) matching images into backend/data/images/<category>/,
then appends new rows to backend/data/catalog.csv using the same schema as the
existing rows (product_id, name, image_url, price, category).

Files are matched by filename prefix (e.g. "mouse*" vs "keyboard*") rather than
by folder alone, so multiple product types can live in the same source folder
without being misclassified. A manifest file tracks which source images have
already been imported so re-running this script never creates duplicate rows,
even if new files are added or removed from the source folder later.

Usage (from backend/):
  .venv\\Scripts\\python.exe scripts/add_local_product_images.py
"""

import csv
import json
import re
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
CATALOG_CSV = DATA_DIR / "catalog.csv"
MANIFEST_PATH = DATA_DIR / "images" / "_import_manifest.json"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".avif", ".bmp"}

# Each job matches files whose name starts with filename_prefix inside source_dir.
IMPORT_JOBS = [
    {
        "source_dir": ROOT.parent / "VERTEX_AI_IMAGES_TRAIN" / "MOUSE",
        "filename_prefix": "mouse",
        "category_dir": "mouse",
        "sku_prefix": "SKU-1",
        "label": "Mouse",
        "category": "Computer Mice",
        "base_price": 15.99,
    },
    {
        "source_dir": ROOT.parent / "VERTEX_AI_IMAGES_TRAIN" / "Keyboard",
        "filename_prefix": "keyboard",
        "category_dir": "keyboard",
        "sku_prefix": "SKU-1",
        "label": "Keyboard",
        "category": "Keyboards",
        "base_price": 19.99,
    },
]


def load_catalog_rows() -> list[dict]:
    if not CATALOG_CSV.exists():
        return []
    with open(CATALOG_CSV, "r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def load_manifest() -> dict:
    if not MANIFEST_PATH.exists():
        return {}
    with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def save_manifest(manifest: dict) -> None:
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(MANIFEST_PATH, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)


def next_sku_number(rows: list[dict], sku_prefix: str) -> int:
    max_num = 0
    for row in rows:
        pid = row.get("product_id", "")
        if pid.startswith(sku_prefix) and pid[len(sku_prefix):].isdigit():
            max_num = max(max_num, int(pid[len(sku_prefix):]))
    return max_num + 1


def next_file_index(category_dir: str) -> int:
    out_dir = DATA_DIR / "images" / category_dir
    if not out_dir.exists():
        return 1
    pattern = re.compile(rf"^{re.escape(category_dir)}_(\d+)\.jpg$")
    max_idx = 0
    for p in out_dir.iterdir():
        m = pattern.match(p.name)
        if m:
            max_idx = max(max_idx, int(m.group(1)))
    return max_idx + 1


def import_job(job: dict, manifest: dict, sku_counters: dict) -> list[dict]:
    source_dir: Path = job["source_dir"]
    if not source_dir.exists():
        print(f"Source folder not found, skipping: {source_dir}")
        return []

    category_dir = job["category_dir"]
    out_dir = DATA_DIR / "images" / category_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    imported_stems = set(manifest.setdefault(category_dir, []))
    prefix = job["filename_prefix"].lower()

    candidates = sorted(
        p for p in source_dir.iterdir()
        if p.suffix.lower() in IMAGE_EXTENSIONS
        and p.stem.lower().startswith(prefix)
        and p.stem.lower() not in imported_stems
    )

    file_idx = next_file_index(category_dir)
    rows = []
    for src_path in candidates:
        file_name = f"{category_dir}_{file_idx:03d}.jpg"
        dest_path = out_dir / file_name
        try:
            with Image.open(src_path) as img:
                img.convert("RGB").save(dest_path, "JPEG", quality=90)
        except Exception as exc:
            print(f"Skipping unreadable image {src_path.name}: {exc}")
            continue

        sku_num = sku_counters[job["sku_prefix"]]
        sku_counters[job["sku_prefix"]] = sku_num + 1
        sku = f"{job['sku_prefix']}{sku_num:03d}"
        price = round(job["base_price"] + sku_num * 0.8, 2)

        rows.append(
            {
                "product_id": sku,
                "name": f"{job['label']} Model {file_idx:02d}",
                "image_url": f"/images/{category_dir}/{file_name}",
                "price": f"{price:.2f}",
                "category": job["category"],
            }
        )
        imported_stems.add(src_path.stem.lower())
        file_idx += 1

    manifest[category_dir] = sorted(imported_stems)
    print(f"{category_dir}: imported {len(rows)} new image(s) from {source_dir}")
    return rows


def main() -> None:
    rows = load_catalog_rows()
    manifest = load_manifest()

    sku_counters: dict[str, int] = {}
    for job in IMPORT_JOBS:
        sku_counters.setdefault(job["sku_prefix"], next_sku_number(rows, job["sku_prefix"]))

    new_rows: list[dict] = []
    for job in IMPORT_JOBS:
        new_rows.extend(import_job(job, manifest, sku_counters))

    save_manifest(manifest)

    if not new_rows:
        print("No new rows to add.")
        return

    fieldnames = ["product_id", "name", "image_url", "price", "category"]
    file_exists = CATALOG_CSV.exists()
    with open(CATALOG_CSV, "a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerows(new_rows)

    print(f"Appended {len(new_rows)} rows to {CATALOG_CSV}")


if __name__ == "__main__":
    main()
