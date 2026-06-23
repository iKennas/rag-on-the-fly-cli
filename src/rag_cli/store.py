"""Index markdown dirs and answer questions with retrieved context."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import numpy as np

from .chunker import (
    Chunk,
    chunks_for_file,
    deserialize_embedding,
    file_hash,
    init_db,
    serialize_embedding,
)
from .ollama import OllamaClient


def cosine_sim(a: list[float], b: list[float]) -> float:
    va = np.array(a, dtype=np.float32)
    vb = np.array(b, dtype=np.float32)
    denom = np.linalg.norm(va) * np.linalg.norm(vb)
    if denom == 0:
        return 0.0
    return float(np.dot(va, vb) / denom)


class RagStore:
    def __init__(self, db_path: Path, ollama: OllamaClient, embed_model: str):
        self.db_path = db_path
        self.ollama = ollama
        self.embed_model = embed_model
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(db_path))
        init_db(self.conn)

    def close(self) -> None:
        self.conn.close()

    def index_dir(self, root: Path) -> int:
        root = root.resolve()
        indexed = 0
        for path in sorted(root.rglob("*")):
            if not path.is_file():
                continue
            pieces = chunks_for_file(path)
            if not pieces:
                continue
            rel = str(path.relative_to(root))
            mtime = path.stat().st_mtime
            digest = file_hash(path)
            row = self.conn.execute(
                "SELECT content_hash FROM files WHERE path = ?", (rel,)
            ).fetchone()
            if row and row[0] == digest:
                continue
            self.conn.execute("DELETE FROM chunks WHERE source = ?", (rel,))
            for piece in pieces:
                emb = self.ollama.embed(self.embed_model, piece)
                self.conn.execute(
                    "INSERT INTO chunks (source, text, embedding) VALUES (?, ?, ?)",
                    (rel, piece, serialize_embedding(emb)),
                )
            self.conn.execute(
                "INSERT OR REPLACE INTO files (path, mtime, content_hash) VALUES (?, ?, ?)",
                (rel, mtime, digest),
            )
            indexed += 1
        self.conn.commit()
        return indexed

    def search(self, query: str, k: int = 4) -> list[Chunk]:
        q_emb = self.ollama.embed(self.embed_model, query)
        rows = self.conn.execute("SELECT id, source, text, embedding FROM chunks").fetchall()
        scored: list[tuple[float, Chunk]] = []
        for rid, source, text, blob in rows:
            emb = deserialize_embedding(blob)
            score = cosine_sim(q_emb, emb)
            scored.append((score, Chunk(rid, source, text, emb)))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [c for _, c in scored[:k]]

    def ask(self, question: str, chat_model: str, k: int = 4) -> str:
        hits = self.search(question, k=k)
        if not hits:
            return "No indexed chunks found. Run `rag-cli index` first."
        context = "\n\n---\n\n".join(
            f"[{h.source}]\n{h.text}" for h in hits
        )
        system = (
            "Answer using only the provided context. "
            "If the answer isn't in the context, say you don't know."
        )
        user = f"Context:\n{context}\n\nQuestion: {question}"
        return self.ollama.chat(chat_model, system, user)
