# Backend MVP (FastAPI + CLIP + Cosine Search)

## 1) Create Local Environment (Workspace Only)

```bash
python -m venv .venv
```

Use the local interpreter for all commands:

- PowerShell: `.\\.venv\\Scripts\\python.exe`

## 2) Install

```bash
.venv\\Scripts\\python.exe -m pip install -r requirements.txt
```

## 3) Prepare Catalog

Edit `data/catalog.csv` with your product metadata and image URLs.

Required columns:
- `product_id`
- `name`
- `image_url`
- `price`
- `category`

## 4) Build Vector Index

```bash
.venv\\Scripts\\python.exe scripts/index_catalog.py
```

This generates:
- `data/catalog_embeddings.npy`
- `data/catalog_records.json`

## 5) Run API

```bash
.venv\\Scripts\\python.exe -m uvicorn app.main:app --reload --port 8000
```

The app serves:
- Frontend demo UI at `http://localhost:8000`
- Image search API at `POST /search-by-image`

The API also supports an optional `query` form field to blend text intent with image search, for example:
"similar product in black color".

## 6) Test Endpoint

```bash
curl -X POST "http://localhost:8000/search-by-image?top_k=5" -F "file=@sample.jpg"
```

## Notes

- For production scale, move to FAISS/Qdrant/Pinecone.
- Add authentication and rate limits before external exposure.

## Google Cloud Run Deployment

From workspace root (`hackathon/`), this backend is deployable with the included container and Cloud Build config:

```bash
gcloud services enable run.googleapis.com cloudbuild.googleapis.com containerregistry.googleapis.com
gcloud builds submit --config cloudbuild.yaml
```

### Runtime Environment Variables

- `MODEL_CACHE_DIR`: local model cache directory (default in container: `/tmp/staples_vision_cache`)
- `TEXT_QUERY_WEIGHT`: local CLIP blend factor for text + image (default `0.3`)
- `EMBEDDING_BACKEND`: `clip` (default, local, no cloud dependency) or `vertex_ai` to compute query/catalog embeddings via Vertex AI's multimodalembedding model instead of local CLIP, while still searching locally. Requires `VERTEX_PROJECT_ID` and Google Cloud credentials (`gcloud auth application-default login` locally, or the Cloud Run service account in production). Rebuild the index after switching: `EMBEDDING_BACKEND=vertex_ai python scripts/index_catalog.py`
- `COLOR_DETECTION_BACKEND`: `heuristic` (default, local pixel-average color guess) or `vision_ai` to detect each product's real dominant color via Vision AI's image-properties model instead of the manual heuristic. Requires the same Google Cloud credentials. Rebuild the index after switching: `COLOR_DETECTION_BACKEND=vision_ai python scripts/index_catalog.py`
- `GCS_INDEX_BUCKET`: if set and local index files are missing, download index files from this bucket
- `GCS_INDEX_PREFIX`: optional folder/prefix for index files in the bucket
- `GCS_EMBEDDINGS_BLOB`: embeddings filename (default `catalog_embeddings.npy`)
- `GCS_RECORDS_BLOB`: records filename (default `catalog_records.json`)
- `USE_VERTEX_VECTOR`: set `true` to use Vertex embeddings + a pre-deployed Vertex Vector Search index/endpoint instead of local NumPy search (separate from `EMBEDDING_BACKEND`; requires the Vector Search index to already contain the current catalog)
- `VERTEX_PROJECT_ID`: GCP project ID hosting Vertex resources
- `VERTEX_REGION`: Vertex region (for example `us-central1`)
- `VERTEX_INDEX_ENDPOINT_ID`: Vertex Vector Search endpoint ID (or full resource name)
- `VERTEX_DEPLOYED_INDEX_ID`: deployed index ID attached to the endpoint
- `VERTEX_EMBEDDING_MODEL`: embedding model name (default `multimodalembedding@001`)

Example:

```bash
gcloud run services update staples-vision-search \
	--set-env-vars GCS_INDEX_BUCKET=YOUR_BUCKET,GCS_INDEX_PREFIX=staples-index
```
