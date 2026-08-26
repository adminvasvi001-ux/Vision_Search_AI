from pathlib import Path
import logging
import traceback

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .models import SearchResponse
from .search_engine import ImageSearchEngine

logger = logging.getLogger("uvicorn.error")

app = FastAPI(title="Staples Image Search API", version="0.1.0")

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
FRONTEND_DIR = Path(__file__).resolve().parents[2] / "frontend"
INDEX_FILE = FRONTEND_DIR / "index.html"

if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")

IMAGES_DIR = DATA_DIR / "images"
if IMAGES_DIR.exists():
    app.mount("/images", StaticFiles(directory=IMAGES_DIR), name="images")

app.state.engine = None
app.state.engine_error = None


@app.on_event("startup")
def startup() -> None:
    try:
        app.state.engine = ImageSearchEngine(data_dir=DATA_DIR)
        app.state.engine_error = None
    except Exception as exc:
        app.state.engine = None
        app.state.engine_error = str(exc)


@app.get("/health")
def health() -> dict[str, str | bool | None]:
    return {
        "status": "ok",
        "engine_ready": app.state.engine is not None,
        "engine_error": app.state.engine_error,
    }


@app.get("/ready")
def ready() -> dict[str, str]:
    if app.state.engine is None:
        raise HTTPException(status_code=503, detail=app.state.engine_error or "Engine not ready")
    return {"status": "ready"}


@app.get("/", include_in_schema=False)
def home() -> FileResponse:
    if not INDEX_FILE.exists():
        raise HTTPException(status_code=404, detail="Frontend index file not found.")
    return FileResponse(INDEX_FILE)


@app.post("/search-by-image", response_model=SearchResponse)
async def search_by_image(
    file: UploadFile = File(...),
    text_query: str = Form(default="", alias="text_query", max_length=200),
    top_k: int = Query(default=10, ge=1, le=50),
) -> SearchResponse:
    if app.state.engine is None:
        raise HTTPException(
            status_code=500,
            detail=app.state.engine_error
            or "Catalog index missing. Run scripts/index_catalog.py first.",
        )

    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Uploaded file must be an image.")

    image_bytes = await file.read()
    if not image_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    try:
        (
            dim,
            matches,
            excluded_count,
            applied_color,
            applied_max_price,
            applied_min_price,
            no_color_match,
        ) = app.state.engine.search(
            image_bytes=image_bytes,
            text_query=text_query,
            top_k=top_k,
        )
    except Exception as exc:
        logger.error("Image search failed: %s", exc)
        traceback.print_exc()
        raise HTTPException(
            status_code=500,
            detail=f"Image search failed: {type(exc).__name__}: {exc}",
        ) from exc

    return SearchResponse(
        query_embedding_dim=dim,
        matches=matches,
        excluded_count=excluded_count,
        applied_color_filter=applied_color,
        applied_max_price=applied_max_price,
        applied_min_price=applied_min_price,
        no_color_match=no_color_match,
    )
