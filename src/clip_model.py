"""Pretrained CLIP embedding wrapper using Hugging Face Transformers."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Sequence

import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)

DEFAULT_MODEL_NAME = "openai/clip-vit-base-patch32"


def l2_normalize(vectors: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """L2-normalize a 1D or 2D float array along its last axis."""
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.size == 0:
        return arr
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    safe_norms = np.maximum(norms, eps)
    return arr / safe_norms


def resolve_device(requested_device: str = "auto") -> tuple[str, str]:
    """Resolve PyTorch device string and a human-readable description.

    Falls back to CPU when CUDA is unavailable or requested incorrectly.
    """
    import torch

    req = (requested_device or "auto").strip().lower()
    cuda_available = torch.cuda.is_available()

    if req == "cpu":
        return "cpu", "cpu"
    if req.startswith("cuda"):
        if cuda_available:
            idx = 0
            if ":" in req:
                try:
                    idx = int(req.split(":", 1)[1])
                except ValueError:
                    idx = 0
            if idx < torch.cuda.device_count():
                name = torch.cuda.get_device_name(idx)
                return f"cuda:{idx}", f"cuda:{idx} ({name})"
            logger.warning("Requested CUDA device %s not found; falling back to cuda:0.", req)
            name = torch.cuda.get_device_name(0)
            return "cuda:0", f"cuda:0 ({name})"
        logger.warning("CUDA requested (%s) but not available; falling back to CPU.", req)
        return "cpu", "cpu (cuda fallback)"
    if req == "auto":
        if cuda_available:
            name = torch.cuda.get_device_name(0)
            return "cuda:0", f"cuda:0 ({name})"
        return "cpu", "cpu"

    logger.warning("Unknown device '%s'; falling back to auto detection.", req)
    if cuda_available:
        name = torch.cuda.get_device_name(0)
        return "cuda:0", f"cuda:0 ({name})"
    return "cpu", "cpu"


def _resolve_model_revision(model_name: str, model_obj: object) -> str:
    """Best-effort detection of the exact pretrained weight commit hash."""
    config = getattr(model_obj, "config", None)
    commit_hash = getattr(config, "_commit_hash", None)
    if commit_hash:
        return str(commit_hash)

    try:
        from huggingface_hub import HfApi  # noqa: F401
        from huggingface_hub.constants import HF_HUB_CACHE

        repo_dir = Path(HF_HUB_CACHE) / f"models--{model_name.replace('/', '--')}"
        ref_main = repo_dir / "refs" / "main"
        if ref_main.is_file():
            sha = ref_main.read_text(encoding="utf-8").strip()
            if sha:
                return sha
    except Exception:
        pass
    return "unknown"


def _extract_feature_tensor(output: object):
    """Handle tensor or BaseModelOutputWithPooling across Transformers versions."""
    import torch

    if isinstance(output, torch.Tensor):
        return output
    pooler = getattr(output, "pooler_output", None)
    if pooler is not None:
        return pooler
    if isinstance(output, (tuple, list)) and len(output) > 0:
        return output[0]
    raise TypeError(f"Unsupported CLIP feature output type: {type(output)!r}")


class CLIPEmbedder:
    """Loads a pretrained CLIP model once per process and computes normalized embeddings."""

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL_NAME,
        device: str = "auto",
    ) -> None:
        import torch
        from transformers import CLIPModel, CLIPProcessor

        self.torch = torch
        self.model_name = model_name
        self.device, self.device_label = resolve_device(device)

        logger.info("Loading CLIP model '%s' on %s ...", self.model_name, self.device_label)
        try:
            self.processor = CLIPProcessor.from_pretrained(self.model_name, local_files_only=True)
            self.model = CLIPModel.from_pretrained(self.model_name, local_files_only=True)
            logger.info("Loaded '%s' from local Hugging Face cache.", self.model_name)
        except OSError:
            logger.info("Model '%s' not found in local cache; downloading from Hugging Face Hub ...", self.model_name)
            self.processor = CLIPProcessor.from_pretrained(self.model_name)
            self.model = CLIPModel.from_pretrained(self.model_name)
        self.model.to(self.device)
        self.model.eval()

        self.revision = _resolve_model_revision(self.model_name, self.model)
        self.embedding_dim = int(self.model.config.projection_dim)
        self.input_image_size = self._detect_input_size()
        logger.info(
            "Loaded '%s' (revision=%s, dim=%d, image_size=%s, device=%s).",
            self.model_name,
            self.revision,
            self.embedding_dim,
            self.input_image_size,
            self.device_label,
        )

    def _detect_input_size(self) -> str:
        ip = getattr(self.processor, "image_processor", None)
        if ip is not None:
            crop = getattr(ip, "crop_size", None)
            if isinstance(crop, dict) and "height" in crop and "width" in crop:
                return f"{crop['width']}x{crop['height']}"
            size = getattr(ip, "size", None)
            if isinstance(size, dict):
                if "height" in size and "width" in size:
                    return f"{size['width']}x{size['height']}"
                if "shortest_edge" in size:
                    return f"{size['shortest_edge']}x{size['shortest_edge']}"
        return "224x224"

    def encode_images(self, images: Sequence[Image.Image], batch_size: int = 32) -> np.ndarray:
        """Encode PIL RGB images into L2-normalized float32 embeddings."""
        if not images:
            return np.empty((0, self.embedding_dim), dtype=np.float32)
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")

        batches: list[np.ndarray] = []
        with self.torch.inference_mode():
            for start in range(0, len(images), batch_size):
                chunk = list(images[start : start + batch_size])
                inputs = self.processor(images=chunk, return_tensors="pt")
                pixel_values = inputs["pixel_values"].to(self.device)
                raw_out = self.model.get_image_features(pixel_values=pixel_values)
                feats = _extract_feature_tensor(raw_out)
                feats = feats.detach().to("cpu", dtype=self.torch.float32).numpy()
                batches.append(l2_normalize(feats))

        return np.vstack(batches).astype(np.float32, copy=False)

    def encode_texts(self, texts: Sequence[str], batch_size: int = 32) -> np.ndarray:
        """Encode natural-language queries into L2-normalized float32 embeddings."""
        if not texts:
            return np.empty((0, self.embedding_dim), dtype=np.float32)
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")

        batches: list[np.ndarray] = []
        with self.torch.inference_mode():
            for start in range(0, len(texts), batch_size):
                chunk = list(texts[start : start + batch_size])
                inputs = self.processor(
                    text=chunk,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                )
                input_ids = inputs["input_ids"].to(self.device)
                attention_mask = inputs["attention_mask"].to(self.device)
                raw_out = self.model.get_text_features(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                )
                feats = _extract_feature_tensor(raw_out)
                feats = feats.detach().to("cpu", dtype=self.torch.float32).numpy()
                batches.append(l2_normalize(feats))

        return np.vstack(batches).astype(np.float32, copy=False)
