"""Swappable ML inference protocols keeping services decoupled from PyTorch/ONNX."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from PIL import Image


@dataclass(frozen=True, slots=True)
class LabelPrediction:
    label: str
    confidence: float


@dataclass(frozen=True, slots=True)
class ClassificationOutput:
    model_name: str
    predictions: tuple[LabelPrediction, ...]
    width: int
    height: int


@dataclass(frozen=True, slots=True)
class EmbeddingOutput:
    model_name: str
    dimensions: int
    norm: float
    vector: tuple[float, ...]


class VisionModelProtocol(Protocol):
    """Contract implemented by any pretrained vision classification & embedding backend."""

    @property
    def is_ready(self) -> bool: ...

    @property
    def device_name(self) -> str: ...

    async def warmup(self) -> None: ...

    async def classify(self, image: Image.Image, top_k: int = 5) -> ClassificationOutput: ...

    async def embed_image(self, image: Image.Image) -> EmbeddingOutput: ...

    async def embed_text(self, text: str) -> EmbeddingOutput: ...

    async def shutdown(self) -> None: ...
