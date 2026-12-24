"""Pretrained timm + OpenCLIP inference engine with dynamic micro-batching and AMP."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any

import numpy as np
from PIL import Image

from app.core.config import Settings
from app.core.exceptions import InferenceUnavailableError
from app.core.logging import get_logger
from app.ml.base import ClassificationOutput, EmbeddingOutput, LabelPrediction

logger = get_logger(__name__)


@dataclass(slots=True)
class _BatchItem:
    image: Image.Image
    top_k: int
    future: asyncio.Future[ClassificationOutput]


def _resolve_device(requested: str, torch_mod: Any) -> str:
    if requested != "auto":
        return requested
    if torch_mod.cuda.is_available():
        return "cuda"
    if getattr(torch_mod.backends, "mps", None) and torch_mod.backends.mps.is_available():
        return "mps"
    return "cpu"


class PretrainedVisionService:
    """Thread-safe async wrapper around pretrained ConvNeXt (timm) and OpenCLIP ViT-B/32."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._device = "cpu"
        self._ready = False
        self._torch: Any = None
        self._classifier: Any = None
        self._classifier_transform: Any = None
        self._imagenet_labels: list[str] = []
        self._clip_model: Any = None
        self._clip_preprocess: Any = None
        self._clip_tokenizer: Any = None
        self._queue: asyncio.Queue[_BatchItem] = asyncio.Queue(maxsize=256)
        self._worker_task: asyncio.Task[None] | None = None

    @property
    def is_ready(self) -> bool:
        return self._ready

    @property
    def device_name(self) -> str:
        return self._device

    async def warmup(self) -> None:
        """Load pretrained weights off the event loop and start the dynamic batch worker."""
        await asyncio.to_thread(self._load_models_sync)
        self._worker_task = asyncio.create_task(self._batch_worker(), name="ml-batch-worker")
        self._ready = True
        logger.info(
            "ml_models_ready",
            classifier=self._settings.classifier_model_name,
            embedder=self._settings.embedding_model_name,
            device=self._device,
        )

    def _load_models_sync(self) -> None:
        import open_clip
        import timm
        import torch
        from timm.data import create_transform, resolve_data_config

        self._torch = torch
        self._device = _resolve_device(self._settings.ml_device, torch)

        # 1. Pretrained ImageNet-22k -> 1k ConvNeXt classifier
        model = timm.create_model(self._settings.classifier_model_name, pretrained=True)
        model.eval().to(self._device)
        data_cfg = resolve_data_config(model.pretrained_cfg, model=model)
        self._classifier_transform = create_transform(**data_cfg, is_training=False)
        self._classifier = model

        imagenet_cfg = model.pretrained_cfg or {}
        label_names = imagenet_cfg.get("label_names")
        if label_names:
            self._imagenet_labels = list(label_names)
        else:
            self._imagenet_labels = [f"class_{i}" for i in range(model.num_classes)]

        # 2. Pretrained OpenCLIP ViT-B/32 multimodal embedding model
        clip_model, _, clip_preprocess = open_clip.create_model_and_transforms(
            self._settings.embedding_model_name,
            pretrained=self._settings.embedding_pretrained,
            device=self._device,
        )
        clip_model.eval()
        self._clip_model = clip_model
        self._clip_preprocess = clip_preprocess
        self._clip_tokenizer = open_clip.get_tokenizer(self._settings.embedding_model_name)

        if self._settings.ml_warmup_enabled:
            dummy = Image.new("RGB", (224, 224), color=(128, 128, 128))
            self._run_classify_batch([dummy], top_k=5)
            self._run_embed_image_sync(dummy)

    async def classify(self, image: Image.Image, top_k: int = 5) -> ClassificationOutput:
        if not self._ready:
            raise InferenceUnavailableError("Classification model is still warming up.")
        loop = asyncio.get_running_loop()
        future: asyncio.Future[ClassificationOutput] = loop.create_future()
        await self._queue.put(_BatchItem(image=image, top_k=top_k, future=future))
        return await future

    async def _batch_worker(self) -> None:
        """Collects concurrent requests within a small window to maximize GPU/CPU utilization."""
        max_batch = self._settings.ml_batch_max_size
        wait_s = self._settings.ml_batch_wait_ms / 1000.0

        while True:
            first = await self._queue.get()
            batch = [first]
            deadline = asyncio.get_running_loop().time() + wait_s

            while len(batch) < max_batch:
                timeout = deadline - asyncio.get_running_loop().time()
                if timeout <= 0:
                    break
                try:
                    batch.append(await asyncio.wait_for(self._queue.get(), timeout=timeout))
                except TimeoutError:
                    break

            try:
                max_k = max(item.top_k for item in batch)
                outputs = await asyncio.to_thread(
                    self._run_classify_batch,
                    [item.image for item in batch],
                    max_k,
                )
                for item, output in zip(batch, outputs, strict=True):
                    if not item.future.done():
                        trimmed = ClassificationOutput(
                            model_name=output.model_name,
                            predictions=output.predictions[: item.top_k],
                            width=output.width,
                            height=output.height,
                        )
                        item.future.set_result(trimmed)
            except Exception as exc:
                for item in batch:
                    if not item.future.done():
                        item.future.set_exception(exc)

    def _run_classify_batch(
        self, images: list[Image.Image], top_k: int
    ) -> list[ClassificationOutput]:
        torch = self._torch
        tensors = torch.stack([self._classifier_transform(img) for img in images]).to(self._device)
        use_amp = self._device == "cuda"

        with (
            torch.inference_mode(),
            torch.amp.autocast(device_type=self._device, enabled=use_amp),
        ):
            logits = self._classifier(tensors)
            probs = torch.softmax(logits, dim=-1)
            values, indices = torch.topk(probs, k=min(top_k, probs.shape[-1]), dim=-1)

        values_cpu = values.detach().float().cpu().numpy()
        indices_cpu = indices.detach().cpu().numpy()

        results: list[ClassificationOutput] = []
        for idx, img in enumerate(images):
            preds = tuple(
                LabelPrediction(
                    label=self._imagenet_labels[int(cls_id)],
                    confidence=round(float(prob), 6),
                )
                for cls_id, prob in zip(indices_cpu[idx], values_cpu[idx], strict=True)
            )
            results.append(
                ClassificationOutput(
                    model_name=self._settings.classifier_model_name,
                    predictions=preds,
                    width=img.width,
                    height=img.height,
                )
            )
        return results

    async def embed_image(self, image: Image.Image) -> EmbeddingOutput:
        if not self._ready:
            raise InferenceUnavailableError("Embedding model is still warming up.")
        return await asyncio.to_thread(self._run_embed_image_sync, image)

    def _run_embed_image_sync(self, image: Image.Image) -> EmbeddingOutput:
        torch = self._torch
        tensor = self._clip_preprocess(image).unsqueeze(0).to(self._device)
        with torch.inference_mode():
            features = self._clip_model.encode_image(tensor)
            features = features / features.norm(dim=-1, keepdim=True)
        vec = features[0].detach().float().cpu().numpy()
        norm = float(np.linalg.norm(vec))
        return EmbeddingOutput(
            model_name=f"{self._settings.embedding_model_name}/{self._settings.embedding_pretrained}",
            dimensions=int(vec.shape[0]),
            norm=round(norm, 6),
            vector=tuple(float(v) for v in vec),
        )

    async def embed_text(self, text: str) -> EmbeddingOutput:
        if not self._ready:
            raise InferenceUnavailableError("Embedding model is still warming up.")
        return await asyncio.to_thread(self._run_embed_text_sync, text)

    def _run_embed_text_sync(self, text: str) -> EmbeddingOutput:
        torch = self._torch
        tokens = self._clip_tokenizer([text]).to(self._device)
        with torch.inference_mode():
            features = self._clip_model.encode_text(tokens)
            features = features / features.norm(dim=-1, keepdim=True)
        vec = features[0].detach().float().cpu().numpy()
        norm = float(np.linalg.norm(vec))
        return EmbeddingOutput(
            model_name=f"{self._settings.embedding_model_name}/{self._settings.embedding_pretrained}",
            dimensions=int(vec.shape[0]),
            norm=round(norm, 6),
            vector=tuple(float(v) for v in vec),
        )

    async def shutdown(self) -> None:
        if self._worker_task is not None:
            self._worker_task.cancel()
            try:
                await self._worker_task
            except asyncio.CancelledError:
                pass
        self._ready = False
