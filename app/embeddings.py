"""Shared Chroma embedding function (ONNX MiniLM — same vector space as all-MiniLM-L6-v2)."""

from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2

from app.config import PROJECT_ROOT

MODEL_DIR = PROJECT_ROOT / ".cache" / "chroma" / "onnx_models" / ONNXMiniLM_L6_V2.MODEL_NAME


def get_embedding_function() -> ONNXMiniLM_L6_V2:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    ONNXMiniLM_L6_V2.DOWNLOAD_PATH = MODEL_DIR
    return ONNXMiniLM_L6_V2()
