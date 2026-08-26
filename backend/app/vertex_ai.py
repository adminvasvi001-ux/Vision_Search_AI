"""Thin wrappers around Vertex AI multimodal embeddings and Vision AI label detection.

Auth: relies on Application Default Credentials (run `gcloud auth application-default
login` locally, or use a service account in production).
"""
import base64
import os

from google.cloud import aiplatform_v1, vision
from google.protobuf import json_format
from google.protobuf.struct_pb2 import Value

from .color_utils import nearest_color_name

MULTIMODAL_EMBEDDING_MODEL = os.getenv("VERTEX_EMBEDDING_MODEL", "multimodalembedding@001")


def _prediction_client(location: str) -> aiplatform_v1.PredictionServiceClient:
    api_endpoint = f"{location}-aiplatform.googleapis.com"
    return aiplatform_v1.PredictionServiceClient(client_options={"api_endpoint": api_endpoint})


def get_image_embedding(
    image_bytes: bytes,
    project: str,
    location: str = "us-central1",
    text: str | None = None,
) -> list[float]:
    """Calls the Vertex AI multimodalembedding model and returns the image embedding vector."""
    client = _prediction_client(location)
    endpoint = (
        f"projects/{project}/locations/{location}/publishers/google/models/"
        f"{MULTIMODAL_EMBEDDING_MODEL}"
    )

    instance_dict: dict = {
        "image": {"bytesBase64Encoded": base64.b64encode(image_bytes).decode("utf-8")},
    }
    if text:
        instance_dict["text"] = text

    instance = json_format.ParseDict(instance_dict, Value())
    response = client.predict(endpoint=endpoint, instances=[instance])

    prediction = json_format.MessageToDict(response.predictions[0])
    return [float(v) for v in prediction["imageEmbedding"]]


def get_text_embedding(
    text: str,
    project: str,
    location: str = "us-central1",
) -> list[float]:
    """Calls the Vertex AI multimodalembedding model and returns the text embedding vector."""
    client = _prediction_client(location)
    endpoint = (
        f"projects/{project}/locations/{location}/publishers/google/models/"
        f"{MULTIMODAL_EMBEDDING_MODEL}"
    )

    instance = json_format.ParseDict({"text": text}, Value())
    response = client.predict(endpoint=endpoint, instances=[instance])

    prediction = json_format.MessageToDict(response.predictions[0])
    return [float(v) for v in prediction["textEmbedding"]]


def detect_labels(image_bytes: bytes, max_results: int = 10) -> list[str]:
    """Calls Vision AI label detection and returns a list of detected label descriptions."""
    client = vision.ImageAnnotatorClient()
    image = vision.Image(content=image_bytes)
    response = client.label_detection(image=image, max_results=max_results)
    if response.error.message:
        raise RuntimeError(response.error.message)
    return [annotation.description for annotation in response.label_annotations]


def detect_dominant_color_name(image_bytes: bytes) -> str:
    """Uses Vision AI's image-properties model to find the image's actual
    dominant color (by pixel fraction), then maps that RGB value to our
    named palette. This looks at the real pixels via the vision model
    instead of a manual/heuristic estimate.
    """
    client = vision.ImageAnnotatorClient()
    image = vision.Image(content=image_bytes)
    response = client.image_properties(image=image)
    if response.error.message:
        raise RuntimeError(response.error.message)

    colors = response.image_properties_annotation.dominant_colors.colors
    if not colors:
        return "gray"

    best = max(colors, key=lambda c: c.pixel_fraction)
    rgb = (best.color.red, best.color.green, best.color.blue)
    return nearest_color_name(rgb)
