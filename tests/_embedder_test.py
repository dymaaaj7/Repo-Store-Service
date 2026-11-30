import numpy as np
import pytest

from repo_store import Embedder, HashingEmbedder, TransformerEmbedder


def test_hashing_embedder_is_normalized_and_deterministic() -> None:
    embedder = HashingEmbedder(dimension=64)
    assert isinstance(embedder, Embedder)
    texts = ["parseHTTPRequest body", "", "parse_http_request"]
    a = embedder.embed(texts)
    assert a.shape == (3, 64)
    np.testing.assert_allclose(np.linalg.norm(a[0]), 1.0, rtol=1e-6)
    assert not a[1].any()  # empty text stays a zero vector
    np.testing.assert_array_equal(a, embedder.embed(texts))


def test_hashing_embedder_splits_identifiers() -> None:
    embedder = HashingEmbedder()
    camel, snake, other = embedder.embed(
        ["parseHttpRequest", "parse_http_request", "render template"],
    )
    assert camel @ snake == pytest.approx(1.0)
    assert camel @ other < 0.5


@pytest.mark.model
def test_transformer_embedder_understands_meaning() -> None:
    embedder = TransformerEmbedder(max_length=256)
    code_hash, code_cart, query = embedder.embed(
        [
            (
                "def hash_password(pw, salt):\n"
                "    return hashlib.pbkdf2_hmac('sha256', pw, salt, 100000)"
            ),
            "def total(items):\n    return sum(i.price * i.qty for i in items)",
            "securely store user credentials",
        ],
    )
    np.testing.assert_allclose(np.linalg.norm(query), 1.0, rtol=1e-5)
    assert query @ code_hash > query @ code_cart


@pytest.mark.model
def test_transformer_padding_does_not_change_embedding() -> None:
    embedder = TransformerEmbedder(max_length=256)
    short = "def add(a, b): return a + b"
    alone = embedder.embed([short])[0]
    batched = embedder.embed([short, "x " * 200])[0]
    np.testing.assert_allclose(alone, batched, atol=1e-4)
