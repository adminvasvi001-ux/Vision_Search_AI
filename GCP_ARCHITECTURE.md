# Staples Visual Search — GCP Implementation Guide

Re-implementing the image-based product search hackathon idea using a fully managed
Google Cloud stack. Every component maps directly to the local prototype, replacing
the local model and in-memory index with production-grade GCP services.

---

## Architecture Overview

```mermaid
flowchart TD
    U[Shopper uploads product image]
    U --> CR[Cloud Run\nFastAPI Service]

    CR --> VAI[Vision AI\nObject Detection + Labels]
    CR --> GEM[Gemini\nSemantic Query Generation]
    CR --> EMB[Vertex AI\nMultimodal Embeddings]

    EMB --> VS[Vertex AI Vector Search\nNearest Neighbor Index]
    VS --> FS[Firestore\nProduct Metadata Lookup]

    FS --> CR
    CR --> UI[Storefront Results\nExact / Similar / Related]

    GCS[(Cloud Storage\nProduct Image Catalog)] --> EMB
    GCS --> VAI
```

---

## Service-by-Service Breakdown

### 1. Cloud Storage — Product Image Catalog

**Role:** Single source of truth for all product images.

- Store every product image under a structured prefix:
  `gs://staples-catalog/products/{product_id}/{image_n}.jpg`
- Images are read by the indexing pipeline (Vertex AI Embeddings) and by
  Vision AI during query enrichment.
- Enable uniform bucket-level access and Lifecycle rules to manage old image
  versions.

```
gs://staples-catalog/
├── products/
│   ├── SKU-1001/
│   │   └── main.jpg
│   ├── SKU-1002/
│   │   └── main.jpg
```

---

### 2. Vision AI — Object Detection & Label Enrichment

**Role:** Understand what is in the uploaded query image before searching.

When a shopper uploads an image, call the **Vision AI Image Annotation API** to:

- Detect dominant objects (`OBJECT_LOCALIZATION`)
- Extract product-relevant labels (`LABEL_DETECTION`)
- Detect logos or brand names (`LOGO_DETECTION`)

This enrichment is passed to Gemini to generate a better text query for
hybrid (vector + keyword) retrieval.

```python
from google.cloud import vision

client = vision.ImageAnnotatorClient()
image = vision.Image(content=image_bytes)

response = client.annotate_image({
    "image": image,
    "features": [
        {"type_": vision.Feature.Type.LABEL_DETECTION, "max_results": 10},
        {"type_": vision.Feature.Type.OBJECT_LOCALIZATION, "max_results": 5},
        {"type_": vision.Feature.Type.LOGO_DETECTION, "max_results": 3},
    ]
})

labels = [a.description for a in response.label_annotations]
objects = [o.name for o in response.localized_object_annotations]
```

---

### 3. Gemini — Semantic Query Generation

**Role:** Turn Vision AI labels into a rich, intent-aware search query.

Feed the detected labels and objects to Gemini to produce a structured search
description that captures product category, material, color, and use-case.
This is used as the text side of the hybrid retrieval.

```python
import vertexai
from vertexai.generative_models import GenerativeModel

vertexai.init(project="your-project-id", location="us-central1")
model = GenerativeModel("gemini-2.0-flash")

prompt = f"""
You are a product search assistant for an office supply store.
Given these detected labels: {labels}
And objects: {objects}
Generate a concise product search query (max 20 words) that captures
the product type, likely use case, and any visible attributes.
Return only the query, no explanation.
"""

response = model.generate_content(prompt)
text_query = response.text.strip()
# Example output: "heavy duty electric stapler for office desk use"
```

---

### 4. Vertex AI — Multimodal Embeddings

**Role:** Convert product images into semantic vectors for similarity search.

Use the **`multimodalembedding@001`** model which produces a 1408-dimension
vector that is jointly aligned for both images and text — so image-to-image
and image-to-text comparisons work in the same space.

#### Offline: Index-time (catalog embedding)

Run once per catalog update or new product ingestion:

```python
from vertexai.vision_models import MultiModalEmbeddingModel, Image

model = MultiModalEmbeddingModel.from_pretrained("multimodalembedding@001")

# For each product image in Cloud Storage:
image = Image.load_from_file("gs://staples-catalog/products/SKU-1001/main.jpg")
embeddings = model.get_embeddings(image=image)
vector = embeddings.image_embedding  # list[float], 1408 dims
```

#### Online: Query-time (user upload embedding)

```python
from vertexai.vision_models import MultiModalEmbeddingModel, Image

model = MultiModalEmbeddingModel.from_pretrained("multimodalembedding@001")

image = Image(image_bytes=uploaded_bytes)
result = model.get_embeddings(image=image, contextual_text=text_query)
query_vector = result.image_embedding  # fused image+text vector
```

---

### 5. Vertex AI Vector Search — Nearest Neighbor Index

**Role:** Find the top-K most visually similar products at low latency.

Vertex AI Vector Search is a fully managed approximate nearest neighbor (ANN)
service. It replaces the in-memory NumPy cosine search from the local prototype.

#### Create the index (one-time setup)

```python
from google.cloud import aiplatform

aiplatform.init(project="your-project-id", location="us-central1")

index = aiplatform.MatchingEngineIndex.create_tree_ah_index(
    display_name="staples-product-image-index",
    contents_delta_uri="gs://staples-catalog/embeddings/",
    dimensions=1408,
    approximate_neighbors_count=150,
    distance_measure_type="DOT_PRODUCT_DISTANCE",
)
```

The embeddings folder contains JSONL files:
```json
{"id": "SKU-1001", "embedding": [0.12, -0.03, ...]}
{"id": "SKU-1002", "embedding": [0.08,  0.21, ...]}
```

#### Deploy and query

```python
index_endpoint = aiplatform.MatchingEngineIndexEndpoint.create(
    display_name="staples-search-endpoint",
    public_endpoint_enabled=True,
)

# Attach index
index_endpoint.deploy_index(
    index=index,
    deployed_index_id="staples_catalog_v1",
)

# At query time:
neighbors = index_endpoint.find_neighbors(
    deployed_index_id="staples_catalog_v1",
    queries=[query_vector],
    num_neighbors=10,
)

matches = neighbors[0]  # list of (id, distance) sorted by similarity
```

---

### 6. Firestore — Product Metadata Store

**Role:** Resolve product IDs returned by Vector Search into full product records.

Firestore stores the catalog metadata (name, price, category, image URL) keyed
by `product_id`. After Vector Search returns a ranked list of IDs, a single
batch read hydrates the result objects.

#### Data model

```
Collection: products
  Document: SKU-1001
    name:      "Stapler Pro"
    image_url: "https://storage.googleapis.com/staples-catalog/..."
    price:     14.99
    category:  "Office Supplies"
    in_stock:  true
    tags:      ["stapler", "desktop", "heavy-duty"]
```

#### Batch read after vector search

```python
from google.cloud import firestore

db = firestore.Client()

ids = [match.id for match in neighbors[0]]
docs = db.get_all([db.collection("products").document(pid) for pid in ids])

results = []
for doc in docs:
    data = doc.to_dict()
    data["product_id"] = doc.id
    results.append(data)
```

---

### 7. Cloud Run — API Service

**Role:** Host the search API and serve the storefront frontend.

Deploy the FastAPI application as a containerized Cloud Run service. Cloud Run
auto-scales from zero and handles HTTPS, IAM, and traffic splitting natively.

#### Dockerfile

```dockerfile
FROM python:3.12-slim

WORKDIR /app
COPY backend/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY backend/ .
COPY frontend/ ../frontend/

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8080"]
```

#### Deploy

```bash
gcloud run deploy staples-visual-search \
  --source . \
  --region us-central1 \
  --allow-unauthenticated \
  --set-env-vars GCP_PROJECT=your-project-id,GCP_REGION=us-central1 \
  --memory 2Gi \
  --cpu 2
```

---

## End-to-End Request Flow

```
1. Shopper uploads image
        ↓
2. Cloud Run receives file (FastAPI POST /search-by-image)
        ↓
3. Vision AI  →  detects labels, objects, logos
        ↓
4. Gemini     →  generates enriched text query from labels
        ↓
5. Vertex AI Embeddings  →  fuses uploaded image + text query → 1408-D vector
        ↓
6. Vertex AI Vector Search  →  top-10 product IDs by cosine similarity
        ↓
7. Firestore  →  batch-fetch product name, price, image URL, category
        ↓
8. Cloud Run  →  returns ranked JSON to frontend
        ↓
9. Frontend renders Exact / Similar / Related result cards
```

---

## Similarity Score & Badge Logic

Same threshold tiers as the local prototype, applied to the Vector Search
`distance` score (DOT_PRODUCT_DISTANCE on unit vectors = cosine similarity):

| Score     | Badge     |
|-----------|-----------|
| ≥ 0.92    | Exact     |
| 0.85–0.92 | Similar   |
| 0.75–0.85 | Related   |
| < 0.75    | Hidden    |

---

## GCP Services Summary

| Service | Local Equivalent | Purpose |
|---|---|---|
| Cloud Storage | `data/catalog.csv` + local image files | Product image repository |
| Vision AI | — (not in local build) | Label & object detection on query image |
| Gemini | — (not in local build) | Text query enrichment from labels |
| Vertex AI Embeddings | `sentence-transformers clip-ViT-B-32` | 1408-D multimodal image vectors |
| Vertex AI Vector Search | NumPy cosine similarity | Scalable ANN index |
| Firestore | `catalog_records.json` | Product metadata store |
| Cloud Run | `uvicorn` local server | Managed API host + frontend server |

---

## Setup Checklist

- [ ] Create GCP project and enable billing
- [ ] Enable APIs: Vision AI, Vertex AI, Cloud Run, Firestore, Cloud Storage
- [ ] Create `gs://staples-catalog` bucket and upload product images
- [ ] Run catalog embedding pipeline → write JSONL to `gs://staples-catalog/embeddings/`
- [ ] Create and deploy Vertex AI Vector Search index
- [ ] Create Firestore `products` collection and seed product records
- [ ] Build and deploy Cloud Run service
- [ ] Configure IAM: Cloud Run SA → `roles/aiplatform.user`, `roles/datastore.user`, `roles/storage.objectViewer`
