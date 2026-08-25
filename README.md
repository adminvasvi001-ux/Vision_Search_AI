# Image-Based Product Search for staples.com and staplesadvantage.com (Hackathon Plan)

This project adds **search by image** for an e-commerce catalog:
- User uploads a product photo.
- System finds the same or visually similar items.
- Results can be blended with text/category/business rules.

## What We Are Building

1. **Image Upload UI** on site search
2. **Vision Embedding Service** to convert image to vector
3. **Vector Search** to find nearest product images
4. **Ranking Layer** for exact/similar scores
5. **Result API** returned to storefront
6. **Demo Frontend** that mimics a Staples-like shopping experience

## MVP Architecture

```mermaid
flowchart LR
    U[Shopper Uploads Image] --> W[Web App Upload Widget]
    W --> A[Search API /search-by-image]
    A --> E[Embedding Model CLIP]
    E --> V[(Vector Index)]
    V --> R[Top-K Similar Products]
    R --> B[Business Ranking Rules]
    B --> UIR[UI Results Grid]
```

## Recommended Stack (Hackathon Friendly)

- **Frontend**: Existing staples.com search page + upload button
- **Backend API**: FastAPI (Python)
- **Embeddings**: OpenCLIP via `sentence-transformers`
- **Vector Index**: NumPy cosine similarity (MVP) or FAISS/Qdrant (upgrade)
- **Storage**: Product image URLs + metadata in CSV/DB

## API Contract

`POST /search-by-image`
- Form field: `file`
- Optional: `top_k` (default 10)

Response:
```json
{
  "query_embedding_dim": 512,
  "matches": [
    {
      "product_id": "SKU-1001",
      "name": "Stapler Pro",
      "image_url": "https://...",
      "price": 14.99,
      "category": "Office Supplies",
      "similarity": 0.932
    }
  ]
}
```

## Exact vs Similar Logic

- **Exact candidate**: similarity >= 0.92
- **Very similar**: 0.85 - 0.92
- **Related**: 0.75 - 0.85
- Below 0.75: hide by default

Tune thresholds using validation set.

## Hackathon Execution Plan

1. Prepare a mini catalog (200-5,000 products with image URLs).
2. Run indexing script to compute catalog embeddings.
3. Start API service.
4. Add upload button in search bar and call API.
5. Show cards with badge: Exact / Similar / Related.
6. Add fallback text search if confidence is low.

## Nice-to-Have Enhancements

- Multi-image per product and average embedding.
- Hybrid ranking: `0.7 * vector_score + 0.3 * text_score`.
- Color/style filtering from metadata.
- Crop object from background before embedding.
- Add click feedback loop for re-ranking.

## Sample Application Included

- Backend API: `backend/app/main.py`
- Search engine: `backend/app/search_engine.py`
- Index script: `backend/scripts/index_catalog.py`
- Frontend (served by FastAPI): `frontend/index.html`, `frontend/styles.css`, `frontend/app.js`

## Local Run

1. Open terminal in `backend/`
2. Create local virtual environment:
  ```bash
  python -m venv .venv
  ```
3. Install dependencies into local environment:
  ```bash
  .venv\\Scripts\\python.exe -m pip install -r requirements.txt
  ```
4. Build the sample vector index:
  ```bash
  .venv\\Scripts\\python.exe scripts/index_catalog.py
  ```
5. Run service:
  ```bash
  .venv\\Scripts\\python.exe -m uvicorn app.main:app --reload --port 8000
  ```
6. Open demo UI:
  `http://localhost:8000`

## Deploy to Google Cloud Run

This repo is now set up for containerized deployment on GCP.

1. In Google Cloud Shell or your local terminal, set project and region:
  ```bash
  gcloud config set project YOUR_PROJECT_ID
  gcloud config set run/region us-central1
  ```

2. Enable required services:
  ```bash
  gcloud services enable run.googleapis.com cloudbuild.googleapis.com containerregistry.googleapis.com
  ```

3. Build and deploy using `cloudbuild.yaml` from the repo root:
  ```bash
  gcloud builds submit --config cloudbuild.yaml
  ```

4. Optional (recommended for larger catalogs): keep index files in GCS and configure runtime env vars:
  ```bash
  gcloud run services update staples-vision-search \
    --set-env-vars GCS_INDEX_BUCKET=YOUR_BUCKET,GCS_INDEX_PREFIX=staples-index
  ```

If `backend/data/catalog_embeddings.npy` and `backend/data/catalog_records.json` are not present in the container, the app will download them from GCS at startup when `GCS_INDEX_BUCKET` is set.
