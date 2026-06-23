import math

import pytest

from rag_cli.chunker import deserialize_embedding, serialize_embedding
from rag_cli.store import cosine_sim


def test_embedding_roundtrip():
    vec = [0.1, -0.2, 0.3, 1.0]
    blob = serialize_embedding(vec)
    back = deserialize_embedding(blob)
    assert len(back) == len(vec)
    for a, b in zip(vec, back):
        assert math.isclose(a, b, rel_tol=1e-5)


def test_cosine_identical():
    v = [1.0, 2.0, 3.0]
    assert cosine_sim(v, v) == pytest.approx(1.0)
