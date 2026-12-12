"""
Model Registry & Lazy Encoder Manager for DeepSearch AI.

Supports selectable embedding models (CLIP ViT-B/32, ViT-L/14, RN50, and
optional SigLIP via open_clip), local cache status checks, and model-aware
index metadata validation.
"""

from __future__ import annotations

import gc
import json
import os
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

import clip
import torch

try:
    import open_clip
except ImportError:
    open_clip = None


@dataclass(frozen=True)
class EmbeddingModelSpec:
    name: str
    backend: str  # "clip" or "open_clip"
    model_id: str
    pretrained: str
    dimension: int
    description: str
    cache_filenames: Tuple[str, ...]


EMBEDDING_MODELS: Dict[str, EmbeddingModelSpec] = {
    "ViT-B/32": EmbeddingModelSpec(
        name="ViT-B/32",
        backend="clip",
        model_id="ViT-B/32",
        pretrained="",
        dimension=512,
        description="Fast CLIP ViT-B/32 (512-d, recommended)",
        cache_filenames=("ViT-B-32.pt",),
    ),
    "ViT-L/14": EmbeddingModelSpec(
        name="ViT-L/14",
        backend="clip",
        model_id="ViT-L/14",
        pretrained="",
        dimension=768,
        description="High-accuracy CLIP ViT-L/14 (768-d)",
        cache_filenames=("ViT-L-14.pt",),
    ),
    "RN50": EmbeddingModelSpec(
        name="RN50",
        backend="clip",
        model_id="RN50",
        pretrained="",
        dimension=1024,
        description="CLIP ResNet-50 (1024-d)",
        cache_filenames=("RN50.pt",),
    ),
    "SigLIP-B/16": EmbeddingModelSpec(
        name="SigLIP-B/16",
        backend="open_clip",
        model_id="ViT-B-16-SigLIP",
        pretrained="webli",
        dimension=768,
        description="Multilingual SigLIP ViT-B/16 (requires open_clip_torch)",
        cache_filenames=(),
    ),
}

VLM_MODELS: List[str] = [
    "Auto (Local VLM / Ollama / Fallback)",
    "BLIP-Base (transformers)",
    "Ollama Vision (llava)",
    "Offline EXIF + OCR Summary",
]


def get_model_cache_status(model_name: str) -> str:
    """Return 'Downloaded / Ready' or 'First-run download required'."""
    spec = EMBEDDING_MODELS.get(model_name)
    if spec is None:
        return "Unknown model"

    if spec.backend == "open_clip":
        if open_clip is None:
            return "Requires: pip install open_clip_torch"
        return "Ready (open_clip)"

    clip_cache = os.path.expanduser("~/.cache/clip")
    if spec.cache_filenames and os.path.isdir(clip_cache):
        for fname in spec.cache_filenames:
            if os.path.exists(os.path.join(clip_cache, fname)):
                return "Downloaded / Ready"
    return "First-run download required"


def read_index_model_meta(catalog_dir: str) -> Optional[Dict[str, Any]]:
    """Read model_name and dimension metadata stored alongside a FAISS index."""
    meta_path = os.path.join(catalog_dir, "model_meta.json")
    if not os.path.exists(meta_path):
        return None
    try:
        with open(meta_path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def write_index_model_meta(catalog_dir: str, model_name: str, dimension: int) -> None:
    """Persist model_name and dimension metadata for a FAISS index."""
    os.makedirs(catalog_dir, exist_ok=True)
    meta_path = os.path.join(catalog_dir, "model_meta.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump({"model_name": model_name, "dimension": int(dimension)}, f, indent=2)


class ModelManager:
    """Lazy-loading manager for vision-text embedding encoders."""

    def __init__(self, device: str) -> None:
        self.device = device
        self.active_name: Optional[str] = None
        self.model: Any = None
        self.preprocess: Any = None
        self.tokenizer: Optional[Callable[[List[str]], torch.Tensor]] = None
        self.dimension: int = 512

    def unload(self) -> None:
        """Release the active model and free device memory."""
        self.model = None
        self.preprocess = None
        self.tokenizer = None
        self.active_name = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        elif hasattr(torch, "mps") and torch.backends.mps.is_available():
            try:
                torch.mps.empty_cache()
            except Exception:
                pass

    def load_model(self, model_name: str) -> Tuple[Any, Any, int]:
        """Load the requested embedding model lazily, unloading any prior model."""
        if model_name not in EMBEDDING_MODELS:
            model_name = "ViT-B/32"

        if self.active_name == model_name and self.model is not None:
            return self.model, self.preprocess, self.dimension

        self.unload()
        spec = EMBEDDING_MODELS[model_name]

        if spec.backend == "open_clip":
            if open_clip is None:
                raise RuntimeError(
                    "SigLIP requires 'open_clip_torch'. Install with: pip install open_clip_torch"
                )
            model, _, preprocess = open_clip.create_model_and_transforms(
                spec.model_id, pretrained=spec.pretrained, device=self.device
            )
            model.eval()
            tok = open_clip.get_tokenizer(spec.model_id)
            self.tokenizer = lambda texts: tok(texts)
        else:
            model, preprocess = clip.load(spec.model_id, device=self.device)
            model.eval()
            self.tokenizer = lambda texts: clip.tokenize(texts, truncate=True)

        self.model = model
        self.preprocess = preprocess
        self.dimension = spec.dimension
        self.active_name = model_name
        return self.model, self.preprocess, self.dimension

    def encode_text(self, text: str) -> torch.Tensor:
        """Encode a text query into an L2-normalized tensor."""
        if self.model is None or self.tokenizer is None:
            raise RuntimeError("No embedding model loaded.")
        tokens = self.tokenizer([text]).to(self.device)
        with torch.no_grad():
            feats = self.model.encode_text(tokens)
            feats = feats / feats.norm(dim=-1, keepdim=True)
        return feats
