import hashlib
import logging
import re
import threading
import warnings
from collections.abc import Sequence
from typing import Any, Protocol, runtime_checkable

import numpy as np
import numpy.typing as npt

logger = logging.getLogger(__name__)

Vectors = npt.NDArray[np.float32]
"""2-D array of shape ``(n, dimension)`` holding L2-normalized rows."""

DEFAULT_MODEL = "jinaai/jina-embeddings-v2-base-code"


@runtime_checkable
class Embedder(Protocol):
    """Turns text into L2-normalized embedding vectors."""

    @property
    def model_name(self) -> str:
        """Identifier of the model; stored in the index to detect changes."""
        ...

    def embed(self, texts: Sequence[str]) -> Vectors:
        """Embed ``texts`` and return one normalized row per text."""
        ...


class TransformerEmbedder:
    """Embedder backed by a Hugging Face transformer model.

    Defaults to ``jinaai/jina-embeddings-v2-base-code``, which is trained on
    pairs of natural language and code. The model is downloaded on first use
    and loaded lazily, so constructing this class is cheap.
    """

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        *,
        max_length: int = 1024,
        batch_size: int = 16,
        device: str | None = None,
    ) -> None:
        """Initialize the embedder.

        Args:
            model_name: Hugging Face model identifier.
            max_length: Maximum number of tokens per text; longer texts are
                truncated.
            batch_size: Number of texts per forward pass.
            device: Torch device, e.g. ``"cuda"``; picked automatically if
                ``None``.
        """
        self._model_name = model_name
        self._max_length = max_length
        self._batch_size = batch_size
        self._device = device
        self._lock = threading.Lock()
        self._tokenizer: Any = None
        self._model: Any = None

    @property
    def model_name(self) -> str:
        """Identifier of the model."""
        return self._model_name

    def load(self) -> None:
        """Load the model now instead of on the first call to ``embed``."""
        with self._lock:
            if self._model is not None:
                return
            import torch
            from transformers import (
                AutoModel,
                AutoTokenizer,
            )

            device = self._device or ("cuda" if torch.cuda.is_available() else "cpu")
            logger.info("Loading %s on %s", self._model_name, device)
            self._tokenizer = AutoTokenizer.from_pretrained(self._model_name)
            with warnings.catch_warnings():
                # Jina's model code warns that `optimum` (only needed for ONNX
                # export) is missing; we never export, so hide the noise.
                warnings.filterwarnings("ignore", message=".*optimum.*")
                self._model = AutoModel.from_pretrained(
                    self._model_name,
                    trust_remote_code=True,
                ).to(device)
            self._model.eval()
            self._device = device

    def embed(self, texts: Sequence[str]) -> Vectors:
        """Embed ``texts`` using attention-masked mean pooling."""
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        self.load()
        import torch

        batches: list[Vectors] = []
        with torch.inference_mode():
            for start in range(0, len(texts), self._batch_size):
                batch = list(texts[start : start + self._batch_size])
                inputs = self._tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=self._max_length,
                    return_tensors="pt",
                ).to(self._device)
                hidden = self._model(**inputs).last_hidden_state
                # Average only over real tokens; padding must not contribute.
                mask = inputs["attention_mask"].unsqueeze(-1).to(hidden.dtype)
                summed = (hidden * mask).sum(dim=1)
                counts = mask.sum(dim=1).clamp(min=1e-9)
                pooled = (summed / counts).float().cpu().numpy()
                batches.append(pooled)
        return _normalize(np.concatenate(batches))


class HashingEmbedder:
    """Bag-of-words embedder using the hashing trick.

    It understands no meaning, only shared words (split on ``snake_case`` and
    ``camelCase``). It is used in tests, where downloading a model is not
    wanted, and as a lexical baseline in the evaluation.
    """

    def __init__(self, dimension: int = 512) -> None:
        """Initialize the embedder with the given vector size."""
        self._dimension = dimension

    @property
    def model_name(self) -> str:
        """Identifier of the model."""
        return f"hashing-{self._dimension}"

    def embed(self, texts: Sequence[str]) -> Vectors:
        """Embed ``texts`` as normalized hashed token counts."""
        vectors = np.zeros((len(texts), self._dimension), dtype=np.float32)
        for row, text in enumerate(texts):
            # Split into words, then split camelCase words into parts.
            tokens = [
                part.lower()
                for word in _TOKEN_RE.findall(text)
                for part in _CAMEL_RE.findall(word)
            ]
            for token in tokens:
                digest = hashlib.blake2b(token.encode(), digest_size=8).digest()
                vectors[row, int.from_bytes(digest) % self._dimension] += 1.0
        return _normalize(vectors)


def _normalize(vectors: Vectors) -> Vectors:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (vectors / norms).astype(np.float32)


_TOKEN_RE = re.compile(r"[A-Za-z]+|\d+")
_CAMEL_RE = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|\d+")
